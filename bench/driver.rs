fn main() {
    let args: Vec<_> = std::env::args().collect();
    let ns = synth(args[2].parse().unwrap(), args[3].parse().unwrap());
    let pins = vec![None; ns.len()];
    let clock = bem::Clock {
        divisions: 480,
        ..Default::default()
    };
    let start = Instant::now();
    let (elapsed, cost, path) = if args[1] == "bem" {
        let plan = bem::solve(&ns, &pins, &clock, None, bem::DEFAULT).unwrap();
        let us = start.elapsed().as_micros();
        let cost: i64 = plan
            .features
            .into_iter()
            .zip(bem::DEFAULT)
            .map(|(x, y)| x * y)
            .sum();
        (us, cost, plan.path)
    } else {
        let sol = solve(&ns, None).unwrap();
        let us = start.elapsed().as_micros();
        assert_eq!(verify_cost(&ns, &sol.path), Some(sol.cost));
        (us, sol.cost, sol.path)
    };
    println!("{elapsed} {cost}");
    // Keep the process alive for the OS peak working set query.
    std::io::stdin().read_line(&mut String::new()).unwrap();
    println!("{path:?}");
}
