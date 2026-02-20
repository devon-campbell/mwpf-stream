//! # Utility: Partition a Stim Detector Error Model into two GraphPiece JSON files
//!
//! Usage:
//!   cargo run --bin partition_dem -- <input.dem> <output_piece0.json> <output_piece1.json>
//!
//! Or, to use the built-in surface code generator (no stim required):
//!   cargo run --bin partition_dem -- --generate d=5 piece0.json piece1.json
//!
//! ## DEM Format
//!
//! A stim `.dem` (Detector Error Model) file lists error mechanisms.  Each line
//! is either:
//!   - `error(<probability>) D<i> D<j> ...`          — a hyperedge
//!   - `error(<probability>) D<i> D<j> ... L<k> ...` — a hyperedge with logical observables
//!   - `detector(<coords>) D<i>`                     — detector coordinates (optional)
//!
//! We parse error lines to extract (detectors, probability) → hyperedge with
//! weight = ln((1-p)/p).
//!
//! ## Partitioning Strategy
//!
//! We assign each detector a "time layer" from its coordinate metadata (the
//! last coordinate is typically time).  If coordinates aren't available, we
//! infer time from detector index order.  We split at the median time layer
//! to produce two roughly equal pieces.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead};

use mwpf_stream::graph_piece::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() >= 5 && args[1] == "--generate" {
        // --generate d=<N> <out0.json> <out1.json>
        let d: usize = args[2]
            .strip_prefix("d=")
            .expect("Expected d=<N>")
            .parse()
            .expect("Invalid distance");
        let out0 = &args[3];
        let out1 = &args[4];

        eprintln!(
            "Generating d={} surface code ({}×{}×{}) and partitioning...",
            d, d, d, 2 * d
        );
        let w = 1.0_f64;
        let (p0, p1) = partition_surface_code(d, w);

        fs::write(out0, p0.to_json().unwrap()).expect("Failed to write piece 0");
        fs::write(out1, p1.to_json().unwrap()).expect("Failed to write piece 1");
        eprintln!("Wrote {} and {}", out0, out1);
        eprintln!(
            "  Piece 0: {} vertices, {} edges, {} boundary, {} remotes",
            p0.internal_vertices,
            p0.hyperedges.len(),
            p0.boundary_vertices.len(),
            p0.remote_count
        );
        eprintln!(
            "  Piece 1: {} vertices, {} edges, {} boundary, {} remotes",
            p1.internal_vertices,
            p1.hyperedges.len(),
            p1.boundary_vertices.len(),
            p1.remote_count
        );
        return;
    }

    if args.len() < 4 {
        eprintln!("Usage:");
        eprintln!("  {} <input.dem> <output0.json> <output1.json>", args[0]);
        eprintln!(
            "  {} --generate d=<N> <output0.json> <output1.json>",
            args[0]
        );
        std::process::exit(1);
    }

    let dem_path = &args[1];
    let out0_path = &args[2];
    let out1_path = &args[3];

    eprintln!("Parsing DEM file: {}", dem_path);
    let (detectors, det_coords, hyperedges) = parse_dem(dem_path);
    eprintln!(
        "  {} detectors, {} error mechanisms",
        detectors.len(),
        hyperedges.len()
    );

    // Assign time layers.
    let time_layers = assign_time_layers(&detectors, &det_coords);

    // Find split point (median time).
    let mut times: Vec<usize> = time_layers.values().copied().collect();
    times.sort();
    times.dedup();
    let t_split = times[times.len() / 2];
    eprintln!("  Splitting at time layer {}", t_split);

    // Partition.
    let (p0, p1) = partition_dem_graph(&detectors, &time_layers, &hyperedges, t_split);

    fs::write(out0_path, p0.to_json().unwrap()).expect("Failed to write piece 0");
    fs::write(out1_path, p1.to_json().unwrap()).expect("Failed to write piece 1");
    eprintln!("Wrote {} and {}", out0_path, out1_path);
}

/// A parsed error mechanism from the DEM.
struct DemHyperedge {
    detectors: Vec<usize>, // global detector indices
    weight: f64,
}

/// Parse a .dem file, returning (set of detector indices, coordinates map, hyperedges).
fn parse_dem(path: &str) -> (HashSet<usize>, HashMap<usize, Vec<f64>>, Vec<DemHyperedge>) {
    let file = fs::File::open(path).expect("Cannot open DEM file");
    let reader = io::BufReader::new(file);

    let mut detectors = HashSet::new();
    let mut coords: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut edges = Vec::new();

    for line in reader.lines() {
        let line = line.unwrap();
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if line.starts_with("error(") {
            let paren_end = line.find(')').unwrap();
            let prob: f64 = line[6..paren_end].parse().unwrap_or(0.001);
            let weight = if prob > 0.0 && prob < 1.0 {
                ((1.0 - prob) / prob).ln()
            } else {
                1.0
            };

            let rest = &line[paren_end + 1..];
            let dets: Vec<usize> = rest
                .split_whitespace()
                .filter(|tok| tok.starts_with('D'))
                .map(|tok| tok[1..].parse::<usize>().unwrap())
                .collect();

            for &d in &dets {
                detectors.insert(d);
            }

            if !dets.is_empty() {
                edges.push(DemHyperedge {
                    detectors: dets,
                    weight,
                });
            }
        } else if line.starts_with("detector(") {
            let paren_end = line.find(')').unwrap();
            let coord_str = &line[9..paren_end];
            let c: Vec<f64> = coord_str
                .split(',')
                .map(|s| s.trim().parse().unwrap_or(0.0))
                .collect();
            let rest = &line[paren_end + 1..];
            if let Some(tok) = rest.split_whitespace().find(|t| t.starts_with('D')) {
                let idx: usize = tok[1..].parse().unwrap();
                detectors.insert(idx);
                coords.insert(idx, c);
            }
        }
    }

    (detectors, coords, edges)
}

/// Assign each detector to a time layer.
fn assign_time_layers(
    detectors: &HashSet<usize>,
    coords: &HashMap<usize, Vec<f64>>,
) -> HashMap<usize, usize> {
    let mut layers = HashMap::new();

    if coords.len() >= detectors.len() / 2 {
        let mut time_vals: Vec<f64> = coords.values().filter_map(|c| c.last().copied()).collect();
        time_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        time_vals.dedup();

        let time_to_layer: HashMap<u64, usize> = time_vals
            .iter()
            .enumerate()
            .map(|(i, &t)| (t.to_bits(), i))
            .collect();

        for (&det, c) in coords {
            if let Some(&t) = c.last() {
                layers.insert(det, time_to_layer[&t.to_bits()]);
            }
        }
        for &det in detectors {
            layers.entry(det).or_insert(0);
        }
    } else {
        let mut sorted: Vec<usize> = detectors.iter().copied().collect();
        sorted.sort();
        for (i, det) in sorted.iter().enumerate() {
            layers.insert(*det, i);
        }
    }

    layers
}

/// Partition the DEM graph at the given time split point.
///
/// Piece 0 gets detectors with `t <= t_split`, piece 1 gets `t > t_split`.
/// Cross-boundary edges are placed in piece 1 with `External(0, ...)` refs,
/// where remote_index=0 refers to piece 0 (resolved at runtime).
fn partition_dem_graph(
    _detectors: &HashSet<usize>,
    time_layers: &HashMap<usize, usize>,
    hyperedges: &[DemHyperedge],
    t_split: usize,
) -> (GraphPiece, GraphPiece) {
    // Classify detectors into piece 0 (t <= t_split) and piece 1 (t > t_split).
    let mut det_to_piece: HashMap<usize, usize> = HashMap::new();
    for (&det, &t) in time_layers {
        det_to_piece.insert(det, if t <= t_split { 0 } else { 1 });
    }

    // Build local index maps for each piece.
    let mut piece0_map: HashMap<usize, usize> = HashMap::new();
    let mut piece1_map: HashMap<usize, usize> = HashMap::new();

    let mut sorted_dets: Vec<usize> = time_layers.keys().copied().collect();
    sorted_dets.sort();

    for det in &sorted_dets {
        match det_to_piece[det] {
            0 => {
                let idx = piece0_map.len();
                piece0_map.insert(*det, idx);
            }
            _ => {
                let idx = piece1_map.len();
                piece1_map.insert(*det, idx);
            }
        }
    }

    // Determine boundary vertices: detectors at exactly t_split in piece 0.
    let boundary0: Vec<usize> = sorted_dets
        .iter()
        .filter(|d| time_layers[d] == t_split)
        .map(|d| piece0_map[d])
        .collect();

    // Piece 1 boundary: detectors at t_split + 1.
    let boundary1: Vec<usize> = sorted_dets
        .iter()
        .filter(|d| time_layers[d] == t_split + 1)
        .filter_map(|d| piece1_map.get(d).copied())
        .collect();

    // Build hyperedges for each piece.
    let mut edges0: Vec<Hyperedge> = Vec::new();
    let mut edges1: Vec<Hyperedge> = Vec::new();
    let mut piece1_has_cross_boundary = false;

    for he in hyperedges {
        let pieces: HashSet<usize> = he.detectors.iter().map(|d| det_to_piece[d]).collect();

        if pieces.len() == 1 {
            // Entirely within one piece.
            let pid = *pieces.iter().next().unwrap();
            let map = if pid == 0 { &piece0_map } else { &piece1_map };
            let verts: Vec<VertexRef> = he
                .detectors
                .iter()
                .map(|d| VertexRef::Internal(map[d]))
                .collect();
            let edge = Hyperedge {
                vertices: verts,
                weight: he.weight,
            };
            if pid == 0 {
                edges0.push(edge);
            } else {
                edges1.push(edge);
            }
        } else {
            // Cross-boundary: place in piece 1.
            // remote_index=0 refers to piece 0 (the only remote neighbor).
            piece1_has_cross_boundary = true;
            let verts: Vec<VertexRef> = he
                .detectors
                .iter()
                .map(|d| {
                    if det_to_piece[d] == 1 {
                        VertexRef::Internal(piece1_map[d])
                    } else {
                        VertexRef::External(0, piece0_map[d]) // remote_index=0
                    }
                })
                .collect();
            edges1.push(Hyperedge {
                vertices: verts,
                weight: he.weight,
            });
        }
    }

    // Piece 0: no external references → remote_count = 0
    let p0 = GraphPiece::new(
        0,
        piece0_map.len(),
        boundary0,
        edges0,
        0,
    );

    // Piece 1: if it has cross-boundary edges, remote_count = 1 (piece 0)
    let remote_count_1 = if piece1_has_cross_boundary { 1 } else { 0 };
    let mut p1 = GraphPiece::new(
        1,
        piece1_map.len(),
        boundary1,
        edges1,
        remote_count_1,
    );

    // In this offline tool, immediately resolve the remote slot.
    if remote_count_1 > 0 {
        p1.resolve_remote(0, 0); // remote[0] → piece_id 0
    }

    (p0, p1)
}