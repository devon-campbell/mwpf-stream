//! # Graph Piece Data Structures for Partitioned Hypergraph Decoding
//!
//! This module defines the data structures for representing *pieces* of a
//! decoding hypergraph. Each piece is a self-contained sub-problem that
//! references vertices in other (possibly not-yet-received) pieces via
//! [`VertexRef::External`].
//!
//! ## Relationship to Fusion Blossom's Boundary Vertices (Vb)
//!
//! In the Fusion Blossom paper (Wu & Zhong, 2023), a partition is defined by
//! choosing a set of **boundary vertices** `Vb ⊂ V_M` (e.g. a minimum vertex
//! cut) that divides the decoding graph into two disjoint vertex sets `V1` and
//! `V2`, such that no edge connects a vertex in `V1` directly to a vertex in
//! `V2`. Every edge either lives entirely within `V1 ∪ Vb` or within `V2 ∪ Vb`.
//! Each sub-problem *duplicates* the boundary vertices: `Vb` appears as
//! **virtual/temporary** vertices in both partitions. After independent solving,
//! the fusion operation recovers the true parity constraints on `Vb`.
//!
//! In our `GraphPiece` formulation the correspondence is:
//!
//! | Fusion Blossom concept        | GraphPiece concept                           |
//! |-------------------------------|----------------------------------------------|
//! | `V1` (or `V2`)                | Internal vertices *not* on the boundary       |
//! | `Vb` in piece *i*             | Internal vertices that are **boundary**        |
//! | `Vb` as seen from the *other* | `External(other_piece_id, index_in_Vb)`       |
//! |   piece                       |                                               |
//!
//! ### Formal definition of boundary vertices in a GraphPiece
//!
//! A vertex `v` with local index `i` in piece `P` is a **boundary vertex** if
//! and only if there exists at least one hyperedge `h` in *some other* piece
//! `P'` (where `P' ≠ P`) such that `h` contains `External(P.piece_id, i)`.
//!
//! Equivalently, from piece `P`'s own perspective: vertex `i` is boundary iff
//! it is referenced as an `External` target by another piece. The piece itself
//! can *detect* which of its vertices are boundary by scanning its own
//! hyperedges for any `External` references — those referenced vertices in the
//! remote piece are the boundary vertices *of that remote piece*. When both
//! pieces are available, we can reconcile: piece `P` knows its own boundary set
//! as the set of local indices that appear as `External(P.piece_id, _)` in any
//! neighboring piece's hyperedges.
//!
//! A practical shortcut: at partition time we *already know* which local
//! vertices sit on the time-boundary, so we record them in
//! [`GraphPiece::boundary_vertices`] directly.
//!
//! This is exactly the set `Vb` from the paper, split across the two pieces.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

// Index of a vertex local to a piece (0-based). (No global indices used)
pub type LocalVertexIndex = usize;

// Unique piece identifier.
pub type PieceId = usize;

// Index into a GraphPiece's Remote vector.
pub type RemoteIndex = usize;

// A reference to a vertex, which may be local or in another piece.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexRef {
    Internal(LocalVertexIndex),
    // A vertex in a not-yet-known external piece.
    // `remote_ind` indexes into `GraphPiece::remote`;
    // `vertex_ind` is the vertex index within that eventual piece.
    External(RemoteIndex, LocalVertexIndex),
}

// A hyperedge connecting one or more vertices with a weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hyperedge {
    // The vertices this hyperedge touches (mix of internal and external).
    pub vertices: Vec<VertexRef>,
    // Edge weight (log-likelihood ratio).  Positive.
    pub weight: f64,
}

// One piece of a partitioned decoding hypergraph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphPiece {
    pub piece_id: PieceId,
    pub internal_vertices: usize,
    pub boundary_vertices: Vec<LocalVertexIndex>,
    pub hyperedges: Vec<Hyperedge>,
    pub remote_count: usize,

    // remote[i] init at None, set to Some(piece_id) when ith neighbor piece arrives
    #[serde(skip)]
    pub remote: Vec<tokio::sync::watch::Sender<Option<PieceId>>>,

}

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------

impl GraphPiece {
    // Serialize to a pretty-printed JSON string.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    // Deserialize from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    // Serialize to compact binary (MessagePack via bincode).
    pub fn to_bytes(&self) -> Result<Vec<u8>, bincode::Error> {
        bincode::serialize(self)
    }

    // Deserialize from binary.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, bincode::Error> {
        bincode::deserialize(bytes)
    }
}

// ---------------------------------------------------------------------------
// Monolithic (non-partitioned) decoding hypergraph — used for testing
// ---------------------------------------------------------------------------

// A complete, monolithic decoding hypergraph (no partitioning).
// Vertex indices are global `0..vertex_count`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonolithicGraph {
    pub vertex_count: usize,
    pub hyperedges: Vec<(Vec<usize>, f64)>, // (global vertex indices, weight)
}

// ---------------------------------------------------------------------------
// Surface code d × d × T graph builder
// ---------------------------------------------------------------------------

// Build the 3-D decoding graph for a `d × d × T` surface code.
//
// The graph models `T` measurement rounds of a rotated surface code.  Vertices
// correspond to detector events.  For simplicity we use the phenomenological
// noise model: each measurement round produces `(d-1)*(d-1)` detector vertices
// arranged in a 2-D grid (matching the X- or Z-stabiliser layout), and
// temporal edges connect corresponding detectors in adjacent rounds.
//
// Vertex indexing: `v(x, y, t) = t * n2d + y * (d-1) + x`
// where `n2d = (d-1) * (d-1)` and `0 <= x,y < d-1`, `0 <= t < T`.
//
// Edges:
//  - Spatial horizontal: `(v(x,y,t), v(x+1,y,t))` for `x < d-2`
//  - Spatial vertical:   `(v(x,y,t), v(x,y+1,t))` for `y < d-2`
//  - Temporal:           `(v(x,y,t), v(x,y,t+1))` for `t < T-1`
//  - Boundary (degree-1) edges on the spatial boundary act as connections
//    to virtual/boundary vertices in the MWPF sense.
//
// All edge weights are set to `weight` (uniform noise).
pub fn build_surface_code_graph(d: usize, t: usize, weight: f64) -> MonolithicGraph {
    let n2d = (d - 1) * (d - 1);
    let vertex_count = n2d * t;

    let idx = |x: usize, y: usize, t_: usize| -> usize { t_ * n2d + y * (d - 1) + x };

    let mut edges: Vec<(Vec<usize>, f64)> = Vec::new();

    for t_ in 0..t {
        for y in 0..d - 1 {
            for x in 0..d - 1 {
                let v = idx(x, y, t_);
                // horizontal
                if x + 1 < d - 1 {
                    edges.push((vec![v, idx(x + 1, y, t_)], weight));
                }
                // vertical
                if y + 1 < d - 1 {
                    edges.push((vec![v, idx(x, y + 1, t_)], weight));
                }
                // temporal
                if t_ + 1 < t {
                    edges.push((vec![v, idx(x, y, t_ + 1)], weight));
                }
                // boundary edges (degree-1 hyperedges to model virtual vertices)
                if x == 0 {
                    edges.push((vec![v], weight));
                }
                if x == d - 2 {
                    edges.push((vec![v], weight));
                }
                if y == 0 {
                    edges.push((vec![v], weight));
                }
                if y == d - 2 {
                    edges.push((vec![v], weight));
                }
            }
        }
    }
    MonolithicGraph {
        vertex_count,
        hyperedges: edges,
    }
}

// ---------------------------------------------------------------------------
// Partition along time axis
// ---------------------------------------------------------------------------

// Partition a `d × d × 2d` surface code graph into two `d × d × d` pieces,
// splitting at the time boundary `t = d`.
//
// Vertices at time layer `t = d-1` in piece 0 are the **boundary vertices**
// (Vb). They appear as *internal* in piece 0 and as *external* references
// in piece 1 — exactly mirroring Fusion Blossom's treatment.
//
// Conversely, vertices at time layer `t = d` (i.e. local `t = 0` in piece 1)
// that are targets of temporal edges from piece 0 are boundary vertices of
// piece 1. They are internal in piece 1 and external in piece 0.
//
// In this implementation we adopt the convention that the temporal edges
// *crossing* the boundary are placed in piece 1 (the "later" piece), with
// the piece-0 endpoint expressed as `External(0, ...)`.
pub fn partition_surface_code(d: usize, weight: f64) -> (GraphPiece, GraphPiece) {
    let t_total = 2 * d;
    let n2d = (d - 1) * (d - 1);
    let t_split = d; // piece 0 owns layers 0..d, piece 1 owns layers d..2d

    let global_idx = |x: usize, y: usize, t_: usize| -> usize { t_ * n2d + y * (d - 1) + x };

    // Each piece has d time layers → d * n2d internal vertices.
    let verts_per_piece = d * n2d;

    // Local index within a piece: same formula but with local time offset.
    let local_idx = |x: usize, y: usize, local_t: usize| -> usize {
        local_t * n2d + y * (d - 1) + x
    };

    // -- Piece 0: time layers [0, d) -----------------------------------------
    let mut edges0: Vec<Hyperedge> = Vec::new();
    let mut boundary0: HashSet<LocalVertexIndex> = HashSet::new();

    for t_ in 0..t_split {
        for y in 0..d - 1 {
            for x in 0..d - 1 {
                let v = local_idx(x, y, t_);
                // spatial horizontal
                if x + 1 < d - 1 {
                    edges0.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x + 1, y, t_)),
                        ],
                        weight,
                    });
                }
                // spatial vertical
                if y + 1 < d - 1 {
                    edges0.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y + 1, t_)),
                        ],
                        weight,
                    });
                }
                // temporal (within piece 0)
                if t_ + 1 < t_split {
                    edges0.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y, t_ + 1)),
                        ],
                        weight,
                    });
                }
                // boundary (degree-1) spatial edges
                if x == 0 {
                    edges0.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
                if x == d - 2 {
                    edges0.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
                if y == 0 {
                    edges0.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
                if y == d - 2 {
                    edges0.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
            }
        }
    }

    // The last time layer of piece 0 (local_t = d-1) contains boundary vertices.
    for y in 0..d - 1 {
        for x in 0..d - 1 {
            boundary0.insert(local_idx(x, y, d - 1));
        }
    }

    // -- Piece 1: time layers [d, 2d) ----------------------------------------
    let mut edges1: Vec<Hyperedge> = Vec::new();
    let mut boundary1: HashSet<LocalVertexIndex> = HashSet::new();

    for local_t in 0..d {
        let global_t = t_split + local_t;
        for y in 0..d - 1 {
            for x in 0..d - 1 {
                let v = local_idx(x, y, local_t);
                // spatial horizontal
                if x + 1 < d - 1 {
                    edges1.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x + 1, y, local_t)),
                        ],
                        weight,
                    });
                }
                // spatial vertical
                if y + 1 < d - 1 {
                    edges1.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y + 1, local_t)),
                        ],
                        weight,
                    });
                }
                // temporal (within piece 1)
                if local_t + 1 < d {
                    edges1.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y, local_t + 1)),
                        ],
                        weight,
                    });
                }
                // boundary (degree-1) spatial edges
                if x == 0 {
                    edges1.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
                if x == d - 2 {
                    edges1.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
                if y == 0 {
                    edges1.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
                if y == d - 2 {
                    edges1.push(Hyperedge {
                        vertices: vec![VertexRef::Internal(v)],
                        weight,
                    });
                }
            }
        }
    }

    // Cross-boundary temporal edges: from piece 0's last layer to piece 1's
    // first layer.  These are placed in piece 1 with piece-0 endpoints as
    // External references.
    for y in 0..d - 1 {
        for x in 0..d - 1 {
            let piece0_local = local_idx(x, y, d - 1); // boundary vertex in piece 0
            let piece1_local = local_idx(x, y, 0);     // boundary vertex in piece 1
            edges1.push(Hyperedge {
                vertices: vec![
                    VertexRef::External(0, piece0_local), // 0 is now remote_ind, not piece_id
                    VertexRef::Internal(piece1_local),
                ],
                weight,
            });
            boundary1.insert(piece1_local);
        }
    }

    let piece0 = GraphPiece {
        piece_id: 0,
        internal_vertices: verts_per_piece,
        boundary_vertices: {
            let mut v: Vec<_> = boundary0.into_iter().collect();
            v.sort();
            v
        },
        hyperedges: edges0,
    };

    let piece1 = GraphPiece {
        piece_id: 1,
        internal_vertices: verts_per_piece,
        boundary_vertices: {
            let mut v: Vec<_> = boundary1.into_iter().collect();
            v.sort();
            v
        },
        hyperedges: edges1,
    };

    (piece0, piece1)
}

// ---------------------------------------------------------------------------
// Reassembly: merge pieces back into a monolithic graph
// ---------------------------------------------------------------------------

// Given a list of `GraphPiece`s, resolve all external references and rebuild
// a single `MonolithicGraph`.
//
// The global vertex index for local vertex `i` of piece `p` is computed as:
// `offset[p] + i`, where `offset[p] = Σ_{q < p} piece[q].internal_vertices`.
pub fn reassemble(pieces: &[GraphPiece]) -> MonolithicGraph {
    // Build offset map: piece_id → global offset.
    let mut offsets: HashMap<PieceId, usize> = HashMap::new();
    let mut running = 0usize;
    for p in pieces {
        offsets.insert(p.piece_id, running);
        running += p.internal_vertices;
    }
    let vertex_count = running;

    let resolve = |vr: &VertexRef, owning_piece: PieceId| -> usize {
        match vr {
            VertexRef::Internal(i) => offsets[&owning_piece] + i,
            VertexRef::External(pid, i) => offsets[pid] + i,
        }
    };

    // Collect all edges; de-duplicate cross-boundary edges that appear in
    // multiple pieces by canonicalising the vertex tuple.
    let mut edge_set: HashSet<(Vec<usize>, u64)> = HashSet::new();

    for p in pieces {
        for h in &p.hyperedges {
            let mut global_verts: Vec<usize> =
                h.vertices.iter().map(|vr| resolve(vr, p.piece_id)).collect();
            global_verts.sort();
            // Use bit-exact weight comparison via u64 bits.
            edge_set.insert((global_verts, h.weight.to_bits()));
        }
    }

    let hyperedges: Vec<(Vec<usize>, f64)> = edge_set
        .into_iter()
        .map(|(vs, wbits)| (vs, f64::from_bits(wbits)))
        .collect();

    MonolithicGraph {
        vertex_count,
        hyperedges,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Round-trip JSON serialization.
    #[test]
    fn test_json_round_trip() {
        let piece = GraphPiece {
            piece_id: 42,
            internal_vertices: 3,
            boundary_vertices: vec![2],
            hyperedges: vec![
                Hyperedge {
                    vertices: vec![VertexRef::Internal(0), VertexRef::Internal(1)],
                    weight: 1.5,
                },
                Hyperedge {
                    vertices: vec![VertexRef::Internal(2), VertexRef::External(7, 0)],
                    weight: 2.3,
                },
                Hyperedge {
                    vertices: vec![VertexRef::Internal(0)],
                    weight: 10.0,
                },
            ],
        };

        let json = piece.to_json().unwrap();
        let recovered = GraphPiece::from_json(&json).unwrap();
        assert_eq!(piece, recovered);
    }

    // Round-trip binary (bincode) serialization.
    #[test]
    fn test_binary_round_trip() {
        let piece = GraphPiece {
            piece_id: 0,
            internal_vertices: 5,
            boundary_vertices: vec![3, 4],
            hyperedges: vec![
                Hyperedge {
                    vertices: vec![
                        VertexRef::Internal(0),
                        VertexRef::Internal(1),
                        VertexRef::External(1, 2),
                    ],
                    weight: 0.7,
                },
            ],
        };

        let bytes = piece.to_bytes().unwrap();
        let recovered = GraphPiece::from_bytes(&bytes).unwrap();
        assert_eq!(piece, recovered);
    }

    // Build d=3 surface code graph (3×3×6) and partition into two 3×3×3 pieces.
    // Verify that the reassembled graph matches the monolithic one.
    #[test]
    fn test_partition_and_reassemble_d3() {
        let d = 3;
        let w = 1.0;
        let mono = build_surface_code_graph(d, 2 * d, w);
        let (p0, p1) = partition_surface_code(d, w);

        // Each piece should have d * (d-1)^2 internal vertices.
        let expected_verts = d * (d - 1) * (d - 1);
        assert_eq!(p0.internal_vertices, expected_verts);
        assert_eq!(p1.internal_vertices, expected_verts);

        // Boundary vertices in piece 0: the last time-layer has (d-1)^2 vertices.
        assert_eq!(p0.boundary_vertices.len(), (d - 1) * (d - 1));
        assert_eq!(p1.boundary_vertices.len(), (d - 1) * (d - 1));

        // Reassemble and compare vertex count.
        let reassembled = reassemble(&[p0.clone(), p1.clone()]);
        assert_eq!(reassembled.vertex_count, mono.vertex_count);

        // Compare edge sets (order-independent).
        let to_set = |edges: &[(Vec<usize>, f64)]| -> HashSet<(Vec<usize>, u64)> {
            edges
                .iter()
                .map(|(vs, w)| {
                    let mut sv = vs.clone();
                    sv.sort();
                    (sv, w.to_bits())
                })
                .collect()
        };

        let mono_set = to_set(&mono.hyperedges);
        let reasm_set = to_set(&reassembled.hyperedges);

        assert_eq!(
            mono_set, reasm_set,
            "Reassembled graph edge set differs from monolithic graph"
        );
    }

    // Same test at d=5 for a larger case.
    #[test]
    fn test_partition_and_reassemble_d5() {
        let d = 5;
        let w = 2.5;
        let mono = build_surface_code_graph(d, 2 * d, w);
        let (p0, p1) = partition_surface_code(d, w);

        let reassembled = reassemble(&[p0, p1]);
        assert_eq!(reassembled.vertex_count, mono.vertex_count);

        let to_set = |edges: &[(Vec<usize>, f64)]| -> HashSet<(Vec<usize>, u64)> {
            edges
                .iter()
                .map(|(vs, w)| {
                    let mut sv = vs.clone();
                    sv.sort();
                    (sv, w.to_bits())
                })
                .collect()
        };
        assert_eq!(to_set(&mono.hyperedges), to_set(&reassembled.hyperedges));
    }

    // Verify that external references in piece 1 correctly point to piece 0's
    // boundary vertices.
    #[test]
    fn test_external_refs_resolve_correctly() {
        let d = 3;
        let w = 1.0;
        let (p0, p1) = partition_surface_code(d, w);

        // Collect all External refs in piece 1.
        let ext_refs: Vec<(PieceId, LocalVertexIndex)> = p1
            .hyperedges
            .iter()
            .flat_map(|h| h.vertices.iter())
            .filter_map(|vr| match vr {
                VertexRef::External(pid, idx) => Some((*pid, *idx)),
                _ => None,
            })
            .collect();

        // All should reference piece 0.
        for (pid, idx) in &ext_refs {
            assert_eq!(*pid, 0);
            assert!(
                *idx < p0.internal_vertices,
                "External ref index {} >= piece 0 vertex count {}",
                idx,
                p0.internal_vertices
            );
            // The referenced vertex should be a boundary vertex of piece 0.
            assert!(
                p0.boundary_vertices.contains(idx),
                "External ref {} is not in piece 0's boundary set",
                idx
            );
        }

        // The number of cross-boundary temporal edges should equal (d-1)^2.
        let cross_edges: Vec<_> = p1
            .hyperedges
            .iter()
            .filter(|h| h.vertices.iter().any(|v| matches!(v, VertexRef::External(_, _))))
            .collect();
        assert_eq!(cross_edges.len(), (d - 1) * (d - 1));
    }

    // Verify piece 0 has NO external references (all internal).
    #[test]
    fn test_piece0_fully_internal() {
        let d = 4;
        let w = 1.0;
        let (p0, _) = partition_surface_code(d, w);

        let has_external = p0.hyperedges.iter().any(|h| {
            h.vertices
                .iter()
                .any(|v| matches!(v, VertexRef::External(_, _)))
        });
        assert!(
            !has_external,
            "Piece 0 should have no external vertex references"
        );
    }

    // Verify that the boundary vertex sets are consistent across the two pieces:
    // every External(0, idx) in piece 1 maps to a boundary vertex of piece 0,
    // and every boundary vertex of piece 1 (local t=0) is an Internal endpoint
    // of a cross-boundary edge.
    #[test]
    fn test_boundary_consistency() {
        let d = 4;
        let w = 1.0;
        let (p0, p1) = partition_surface_code(d, w);

        let n2d = (d - 1) * (d - 1);

        // Piece 0 boundary = last time layer.
        for &bv in &p0.boundary_vertices {
            let local_t = bv / n2d;
            assert_eq!(local_t, d - 1, "Piece 0 boundary vertex not in last time layer");
        }

        // Piece 1 boundary = first time layer.
        for &bv in &p1.boundary_vertices {
            let local_t = bv / n2d;
            assert_eq!(local_t, 0, "Piece 1 boundary vertex not in first time layer");
        }

        // Sizes match.
        assert_eq!(p0.boundary_vertices.len(), n2d);
        assert_eq!(p1.boundary_vertices.len(), n2d);
    }

    // Test serialization of the partition outputs to JSON files (simulated).
    #[test]
    fn test_serialize_partitioned_pieces() {
        let d = 3;
        let w = 1.0;
        let (p0, p1) = partition_surface_code(d, w);

        let j0 = p0.to_json().unwrap();
        let j1 = p1.to_json().unwrap();

        // Verify we can parse them back.
        let r0 = GraphPiece::from_json(&j0).unwrap();
        let r1 = GraphPiece::from_json(&j1).unwrap();

        assert_eq!(p0, r0);
        assert_eq!(p1, r1);

        // Print sizes for information.
        eprintln!("Piece 0 JSON size: {} bytes", j0.len());
        eprintln!("Piece 1 JSON size: {} bytes", j1.len());
    }

    // Demonstrate building and partitioning with a hyperedge (degree > 2).
    #[test]
    fn test_hyperedge_with_three_vertices() {
        // Manually construct a tiny graph with a hyperedge, then partition.
        let piece = GraphPiece {
            piece_id: 0,
            internal_vertices: 4,
            boundary_vertices: vec![3],
            hyperedges: vec![
                // A 3-vertex hyperedge (as in MWPF).
                Hyperedge {
                    vertices: vec![
                        VertexRef::Internal(0),
                        VertexRef::Internal(1),
                        VertexRef::Internal(2),
                    ],
                    weight: 60.0,
                },
                // A cross-boundary edge with an external vertex.
                Hyperedge {
                    vertices: vec![
                        VertexRef::Internal(3),
                        VertexRef::External(1, 0),
                    ],
                    weight: 100.0,
                },
            ],
        };

        let json = piece.to_json().unwrap();
        let recovered = GraphPiece::from_json(&json).unwrap();
        assert_eq!(piece, recovered);

        // Verify the hyperedge has 3 vertices.
        assert_eq!(piece.hyperedges[0].vertices.len(), 3);
    }
}