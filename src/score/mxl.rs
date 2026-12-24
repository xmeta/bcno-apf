use super::Result;
use std::{
    fs,
    io::{Cursor, Read, Write},
    path::Path,
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipArchive, ZipWriter};

const LIMIT: u64 = 64 * 1024 * 1024;
const CONTAINER: &str = "META-INF/container.xml";
const MEDIA: &str = "application/vnd.recordare.musicxml+xml";

fn is_mxl(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x.eq_ignore_ascii_case("mxl"))
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn entry<R: Read + std::io::Seek>(
    zip: &mut ZipArchive<R>,
    name: &str,
    limit: u64,
) -> Result<String> {
    let file = zip.by_name(name).map_err(err)?;
    if file.size() > limit {
        return Err("MXL entry exceeds size limit".into());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes).map_err(err)?;
    if bytes.len() as u64 > limit {
        return Err("MXL entry exceeds size limit".into());
    }
    String::from_utf8(bytes).map_err(err)
}
fn decode<R: Read + std::io::Seek>(reader: R) -> Result<String> {
    let mut zip = ZipArchive::new(reader).map_err(err)?;
    let container = entry(&mut zip, CONTAINER, 1024 * 1024)?;
    let doc = roxmltree::Document::parse(&container).map_err(err)?;
    let root = doc.root_element();
    if root.tag_name().name() != "container" {
        return Err("invalid MXL container".into());
    }
    let path = root
        .children()
        .find(|n| n.tag_name().name() == "rootfiles")
        .and_then(|n| n.children().find(|n| n.tag_name().name() == "rootfile"))
        .and_then(|n| n.attribute("full-path"))
        .ok_or("missing MXL rootfile")?;
    if path.is_empty()
        || path.contains(['\\', ':'])
        || path
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err("invalid MXL rootfile path".into());
    }
    entry(&mut zip, path, LIMIT)
}
fn plain(reader: impl Read, limit: u64) -> Result<String> {
    let mut bytes = Vec::new();
    reader.take(limit + 1).read_to_end(&mut bytes).map_err(err)?;
    if bytes.len() as u64 > limit {
        return Err("MusicXML input exceeds 64 MiB size limit".into());
    }
    String::from_utf8(bytes).map_err(err)
}
fn read_plain(path: &str) -> Result<String> {
    let file = fs::File::open(path).map_err(err)?;
    if file.metadata().map_err(err)?.len() > LIMIT {
        return Err("MusicXML input exceeds 64 MiB size limit".into());
    }
    plain(file, LIMIT)
}
pub fn read(path: &str) -> Result<String> {
    if is_mxl(path) {
        decode(fs::File::open(path).map_err(err)?)
    } else {
        read_plain(path)
    }
    .map_err(|e| format!("{path}: {e}"))
}
fn encode(xml: &str, limit: u64) -> Result<Vec<u8>> {
    if xml.len() as u64 > limit {
        return Err("MXL output exceeds size limit".into());
    }
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let compressed = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    zip.start_file("mimetype", stored).map_err(err)?;
    zip.write_all(b"application/vnd.recordare.musicxml")
        .map_err(err)?;
    zip.start_file(CONTAINER, compressed).map_err(err)?;
    write!(zip, "<?xml version=\"1.0\" encoding=\"UTF-8\"?><container><rootfiles><rootfile full-path=\"score.musicxml\" media-type=\"{MEDIA}\"/></rootfiles></container>").map_err(err)?;
    zip.start_file("score.musicxml", compressed).map_err(err)?;
    zip.write_all(xml.as_bytes()).map_err(err)?;
    Ok(zip.finish().map_err(err)?.into_inner())
}
pub fn write(path: &str, xml: &str) -> Result<()> {
    write_limited(path, xml, LIMIT)
}

// New opt-in repair path publishes only after the complete verified output is ready.
pub(super) fn write_atomic(path: &str, xml: &str) -> Result<()> {
    let bytes = if is_mxl(path) { encode(xml, LIMIT)? } else { xml.as_bytes().to_vec() };
    super::write_new_atomic(path, &bytes)
}
fn write_limited(path: &str, xml: &str, limit: u64) -> Result<()> {
    let bytes = if is_mxl(path) {
        encode(xml, limit)?
    } else {
        xml.as_bytes().to_vec()
    };
    let mut file = fs::File::create_new(path).map_err(err)?;
    file.write_all(&bytes).map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plain_input_bounds_and_utf8() {
        let xml = b"<score-partwise/>";
        assert_eq!(plain(Cursor::new(xml), xml.len() as u64).unwrap(), "<score-partwise/>");
        assert!(plain(Cursor::new(xml), xml.len() as u64 - 1).is_err());
        assert!(plain(Cursor::new([255]), 1).is_err());
        assert_eq!(plain(Cursor::new([]), 1).unwrap(), "");
        let short = std::io::repeat(b' ').take(LIMIT);
        assert_eq!(plain(short, LIMIT).unwrap().len() as u64, LIMIT);
        assert!(plain(std::io::repeat(b' ').take(LIMIT + 1), LIMIT).is_err());
    }
    #[test]
    fn atomic_publication_preserves_existing_output() {
        let dir = std::env::temp_dir().join(format!(
            "bcno-mxl-atomic-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        for extension in ["mxl", "musicxml"] {
            let path = dir.join(format!("output.{extension}"));
            let name = path.to_str().unwrap();
            // Empty, metadata-only XML; no musical note or sequence.
            let xml = "<score-partwise/>";
            write_atomic(name, xml).unwrap();
            assert_eq!(read(name).unwrap(), xml);
            let existing = fs::read(&path).unwrap();
            assert!(write_atomic(name, "<other/>").is_err());
            assert_eq!(fs::read(&path).unwrap(), existing);
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn output_limit_before_creation() {
        let path = std::env::temp_dir().join(format!(
            "bcno-limit-{}-{}.mxl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let name = path.to_str().unwrap();
        let xml = "<score-partwise/>";
        assert!(write_limited(name, xml, xml.len() as u64 - 1).is_err());
        assert!(!path.exists());
        write_limited(name, xml, xml.len() as u64).unwrap();
        assert_eq!(read(name).unwrap(), xml);
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn entry_negative_cases() {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file("bad", SimpleFileOptions::default()).unwrap();
        zip.write_all(&[255, 255]).unwrap();
        let mut archive = ZipArchive::new(zip.finish().unwrap()).unwrap();
        assert!(entry(&mut archive, "bad", 1).is_err());
        assert!(entry(&mut archive, "bad", 2).is_err());
        assert!(entry(&mut archive, "missing", 2).is_err());
        assert!(decode(archive.into_inner()).is_err());
    }
    #[test]
    fn roundtrip() {
        let xml = "<score-partwise version=\"4.0\"/>";
        let bytes = encode(xml, LIMIT).unwrap();
        assert_eq!(decode(Cursor::new(bytes)).unwrap(), xml);
        assert!(decode(Cursor::new(b"not zip")).is_err());
    }
    #[test]
    fn nested_root_and_invalid_path() {
        for path in ["nested/score.xml", "../score.xml"] {
            let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
            zip.start_file(CONTAINER, SimpleFileOptions::default())
                .unwrap();
            write!(
                zip,
                "<container><rootfiles><rootfile full-path=\"{path}\"/></rootfiles></container>"
            )
            .unwrap();
            zip.start_file(path, SimpleFileOptions::default()).unwrap();
            zip.write_all(b"<score-partwise/>").unwrap();
            let result = decode(zip.finish().unwrap());
            assert_eq!(result.is_ok(), path.starts_with("nested"));
        }
    }
}
