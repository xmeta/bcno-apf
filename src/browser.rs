//! Single-use WASM instance. The worker discards the instance after each job.
use crate::{bem, score};
use std::cell::RefCell;

#[derive(Default)]
struct Job {
    input: Vec<u8>,
    model: Vec<u8>,
    output: Vec<u8>,
    used: bool,
}
thread_local! { static JOB: RefCell<Job> = RefCell::new(Job::default()); }

#[no_mangle]
pub extern "C" fn browser_prepare(input_len: u32, model_len: u32) -> u32 {
    JOB.with(|cell| {
        let mut job = cell.borrow_mut();
        if job.used
            || input_len == 0
            || input_len > 4 * 1024 * 1024
            || model_len == 0
            || model_len as usize > bem::history::MAX_BYTES
        {
            return 0;
        }
        job.input.resize(input_len as usize, 0);
        job.model.resize(model_len as usize, 0);
        1
    })
}
#[no_mangle]
pub extern "C" fn browser_input_ptr() -> *mut u8 {
    JOB.with(|cell| cell.borrow_mut().input.as_mut_ptr())
}
#[no_mangle]
pub extern "C" fn browser_model_ptr() -> *mut u8 {
    JOB.with(|cell| cell.borrow_mut().model.as_mut_ptr())
}
#[no_mangle]
pub extern "C" fn browser_run(format: u32, mode: u32) -> u32 {
    JOB.with(|cell| {
        let mut job = cell.borrow_mut();
        if job.used {
            return 0;
        }
        job.used = true;
        let result = bem::history::Learned::decode(&job.model)
            .ok_or_else(|| "Invalid history model".to_string())
            .and_then(|model| {
                score::browser_generate(&job.input, format, mode, Box::leak(Box::new(model)))
            });
        match result {
            Ok(text) => {
                job.output = text.into_bytes();
                1
            }
            Err(error) => {
                job.output = error.into_bytes();
                0
            }
        }
    })
}
#[no_mangle]
pub extern "C" fn browser_output_ptr() -> *const u8 {
    JOB.with(|cell| cell.borrow().output.as_ptr())
}
#[no_mangle]
pub extern "C" fn browser_output_len() -> usize {
    JOB.with(|cell| cell.borrow().output.len())
}
