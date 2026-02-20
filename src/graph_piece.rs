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
//! | `Vb` as seen from the *other* | `External(remote_index, vertex_index)`        |
//! |   piece                       |                                               |
//!
//! ### Formal definition of boundary vertices in a GraphPiece
//!
//! A vertex `v` with local index `i` in piece `P` is a **boundary vertex** if
//! and only if there exists at least one hyperedge `h` in *some other* piece
//! `P'` (where `P' ≠ P`) such that `h` references vertex `i` of `P` via an
//! External ref whose remote slot resolves to `P.piece_id`.
//!
//! A practical shortcut: at partition time we *already know* which local
//! vertices sit on the time-boundary, so we record them in
//! [`GraphPiece::boundary_vertices`] directly.
//!
//! ### External refs and the Remote vector
//!
//! `External(remote_index, vertex_index)` does NOT store a piece_id directly.
//! Instead, `remote_index` indexes into the piece's `remote` vector, which
//! is a list of `tokio::sync::watch` channels. Each channel starts as `None`
//! and is set to `Some(piece_id)` when the corresponding neighbor piece
//! arrives at runtime. This allows blocks to be constructed before their
//! neighbors are known — essential for streaming decoding.
//!
//! For serialization, only `remote_count` is stored (the length of the remote
//! vector). The actual watch channels are rebuilt after deserialization via
//! [`GraphPiece::init_runtime`].

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use tokio::sync::watch;

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// Index of a vertex local to a piece (0-based). No global indices are used.
pub type LocalVertexIndex = usize;

/// Unique piece identifier.
pub type PieceId = usize;

/// Index into a GraphPiece's `remote` vector.
pub type RemoteIndex = usize;

/// A reference to a vertex, which may be local or in another piece.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexRef {
    /// A vertex owned by this piece, identified by its local 0-based index.
    Internal(LocalVertexIndex),
    /// A vertex in an external piece (possibly not yet arrived).
    /// `remote_index` indexes into `GraphPiece::remote`.
    /// `vertex_index` is the local vertex index within that eventual piece.
    External(RemoteIndex, LocalVertexIndex),
}

/// A hyperedge connecting one or more vertices with a weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hyperedge {
    /// The vertices this hyperedge touches (mix of internal and external).
    pub vertices: Vec<VertexRef>,
    /// Edge weight (log-likelihood ratio). Positive.
    pub weight: f64,
}

/// One piece of a partitioned decoding hypergraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphPiece {
    /// Unique identifier for this piece.
    pub piece_id: PieceId,
    /// Number of vertices local to this piece, indexed `0..internal_vertices`.
    pub internal_vertices: usize,
    /// Local vertex indices that are boundary vertices (shared with a neighbor).
    pub boundary_vertices: Vec<LocalVertexIndex>,
    /// All hyperedges in this piece (may reference external vertices).
    pub hyperedges: Vec<Hyperedge>,
    /// Number of distinct external pieces this block references.
    /// Equal to the length of the `remote` vector.
    pub remote_count: usize,

    /// Watch channels: `remote[i]` starts as `None`, set to `Some(piece_id)`
    /// when the i-th neighboring piece arrives.
    /// Each entry is `(Sender, Receiver)`. We must keep the Receiver alive
    /// so that `send()` doesn't fail due to no receivers.
    /// Skipped during serialization; rebuilt at runtime via `remote_count`.
    #[serde(skip)]
    pub remote: Vec<(watch::Sender<Option<PieceId>>, watch::Receiver<Option<PieceId>>)>,
}

// Manual PartialEq: ignore the `remote` field (not serializable, runtime-only).
impl PartialEq for GraphPiece {
    fn eq(&self, other: &Self) -> bool {
        self.piece_id == other.piece_id
            && self.internal_vertices == other.internal_vertices
            && self.boundary_vertices == other.boundary_vertices
            && self.hyperedges == other.hyperedges
            && self.remote_count == other.remote_count
    }
}

// ---------------------------------------------------------------------------
// Construction & runtime helpers
// ---------------------------------------------------------------------------

impl GraphPiece {
    /// Create a new GraphPiece. The `remote` vector is initialized with
    /// `remote_count` watch channels, all set to `None`.
    pub fn new(
        piece_id: PieceId,
        internal_vertices: usize,
        boundary_vertices: Vec<LocalVertexIndex>,
        hyperedges: Vec<Hyperedge>,
        remote_count: usize,
    ) -> Self {
        let remote = (0..remote_count)
            .map(|_| watch::channel(None))  // returns (Sender, Receiver)
            .collect();
        GraphPiece {
            piece_id,
            internal_vertices,
            boundary_vertices,
            hyperedges,
            remote_count,
            remote,
        }
    }

    /// Rebuild the watch channels after deserialization.
    /// Must be called before using the piece in an async runtime.
    pub fn init_runtime(&mut self) {
        self.remote = (0..self.remote_count)
            .map(|_| watch::channel(None))
            .collect();
    }

    /// Notify this piece that its `remote_index`-th neighbor has arrived
    /// with the given `piece_id`.
    pub fn resolve_remote(&self, remote_index: RemoteIndex, piece_id: PieceId) {
        self.remote[remote_index]
            .0  // the Sender
            .send(Some(piece_id))
            .expect("watch receiver dropped");
    }

    /// Look up the current piece_id for a remote slot.
    /// Returns `None` if the neighbor hasn't arrived yet.
    pub fn get_remote_piece_id(&self, remote_index: RemoteIndex) -> Option<PieceId> {
        *self.remote[remote_index].0.borrow()  // borrow from Sender
    }

    /// Resolve an External vertex ref to `(piece_id, vertex_index)`.
    /// Returns `None` if the remote slot hasn't been filled yet.
    pub fn resolve_external(&self, vr: &VertexRef) -> Option<(PieceId, LocalVertexIndex)> {
        match vr {
            VertexRef::Internal(_) => None,
            VertexRef::External(remote_ind, vertex_ind) => {
                self.get_remote_piece_id(*remote_ind).map(|pid| (pid, *vertex_ind))
            }
        }
    }

    /// Check whether all remote slots have been resolved.
    pub fn all_remotes_resolved(&self) -> bool {
        self.remote.iter().all(|(s, _)| s.borrow().is_some())
    }
}

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------

impl GraphPiece {
    /// Serialize to a pretty-printed JSON string.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize from a JSON string.
    /// Note: call `init_runtime()` afterward to rebuild watch channels.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Serialize to compact binary (bincode).
    pub fn to_bytes(&self) -> Result<Vec<u8>, bincode::Error> {
        bincode::serialize(self)
    }

    /// Deserialize from binary.
    /// Note: call `init_runtime()` afterward to rebuild watch channels.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, bincode::Error> {
        bincode::deserialize(bytes)
    }
}

// ---------------------------------------------------------------------------
// Monolithic (non-partitioned) decoding hypergraph — used for testing
// ---------------------------------------------------------------------------

/// A complete, monolithic decoding hypergraph (no partitioning).
/// Vertex indices are global `0..vertex_count`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonolithicGraph {
    pub vertex_count: usize,
    pub hyperedges: Vec<(Vec<usize>, f64)>, // (global vertex indices, weight)
}

// ---------------------------------------------------------------------------
// Surface code d × d × T graph builder
// ---------------------------------------------------------------------------

/// Build the 3-D decoding graph for a `d × d × T` surface code.
///
/// Vertex indexing: `v(x, y, t) = t * n2d + y * (d-1) + x`
/// where `n2d = (d-1) * (d-1)` and `0 <= x,y < d-1`, `0 <= t < T`.
///
/// Edges:
///  - Spatial horizontal: `(v(x,y,t), v(x+1,y,t))` for `x < d-2`
///  - Spatial vertical:   `(v(x,y,t), v(x,y+1,t))` for `y < d-2`
///  - Temporal:           `(v(x,y,t), v(x,y,t+1))` for `t < T-1`
///  - Boundary (degree-1) edges on all four spatial sides
///
/// All edge weights are set to `weight` (uniform noise).
pub fn build_surface_code_graph(d: usize, t: usize, weight: f64) -> MonolithicGraph {
    let n2d = (d - 1) * (d - 1);
    let vertex_count = n2d * t;

    let idx = |x: usize, y: usize, t_: usize| -> usize { t_ * n2d + y * (d - 1) + x };

    let mut edges: Vec<(Vec<usize>, f64)> = Vec::new();

    for t_ in 0..t {
        for y in 0..d - 1 {
            for x in 0..d - 1 {
                let v = idx(x, y, t_);
                if x + 1 < d - 1 {
                    edges.push((vec![v, idx(x + 1, y, t_)], weight));
                }
                if y + 1 < d - 1 {
                    edges.push((vec![v, idx(x, y + 1, t_)], weight));
                }
                if t_ + 1 < t {
                    edges.push((vec![v, idx(x, y, t_ + 1)], weight));
                }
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

/// Partition a `d × d × 2d` surface code graph into two `d × d × d` pieces,
/// splitting at the time boundary `t = d`.
///
/// Piece 0 has `remote_count = 0` (no external references).
/// Piece 1 has `remote_count = 1` (one neighbor: piece 0).
///   - All cross-boundary edges in piece 1 use `External(0, ...)` where
///     `0` is the remote_index (not the piece_id).
///   - At runtime, `piece1.resolve_remote(0, piece0.piece_id)` fills in
///     the actual piece_id.
pub fn partition_surface_code(d: usize, weight: f64) -> (GraphPiece, GraphPiece) {
    let n2d = (d - 1) * (d - 1);
    let t_split = d;
    let verts_per_piece = d * n2d;

    let local_idx = |x: usize, y: usize, local_t: usize| -> usize {
        local_t * n2d + y * (d - 1) + x
    };

    // Helper: push spatial boundary edges for a vertex at (x, y).
    let push_spatial_boundaries = |v: usize, x: usize, y: usize, d: usize, edges: &mut Vec<Hyperedge>, weight: f64| {
        if x == 0 {
            edges.push(Hyperedge { vertices: vec![VertexRef::Internal(v)], weight });
        }
        if x == d - 2 {
            edges.push(Hyperedge { vertices: vec![VertexRef::Internal(v)], weight });
        }
        if y == 0 {
            edges.push(Hyperedge { vertices: vec![VertexRef::Internal(v)], weight });
        }
        if y == d - 2 {
            edges.push(Hyperedge { vertices: vec![VertexRef::Internal(v)], weight });
        }
    };

    // -- Piece 0: time layers [0, d) -----------------------------------------
    let mut edges0: Vec<Hyperedge> = Vec::new();
    let mut boundary0: HashSet<LocalVertexIndex> = HashSet::new();

    for t_ in 0..t_split {
        for y in 0..d - 1 {
            for x in 0..d - 1 {
                let v = local_idx(x, y, t_);
                if x + 1 < d - 1 {
                    edges0.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x + 1, y, t_)),
                        ],
                        weight,
                    });
                }
                if y + 1 < d - 1 {
                    edges0.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y + 1, t_)),
                        ],
                        weight,
                    });
                }
                if t_ + 1 < t_split {
                    edges0.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y, t_ + 1)),
                        ],
                        weight,
                    });
                }
                push_spatial_boundaries(v, x, y, d, &mut edges0, weight);
            }
        }
    }

    for y in 0..d - 1 {
        for x in 0..d - 1 {
            boundary0.insert(local_idx(x, y, d - 1));
        }
    }

    // -- Piece 1: time layers [d, 2d) ----------------------------------------
    let mut edges1: Vec<Hyperedge> = Vec::new();
    let mut boundary1: HashSet<LocalVertexIndex> = HashSet::new();

    for local_t in 0..d {
        for y in 0..d - 1 {
            for x in 0..d - 1 {
                let v = local_idx(x, y, local_t);
                if x + 1 < d - 1 {
                    edges1.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x + 1, y, local_t)),
                        ],
                        weight,
                    });
                }
                if y + 1 < d - 1 {
                    edges1.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y + 1, local_t)),
                        ],
                        weight,
                    });
                }
                if local_t + 1 < d {
                    edges1.push(Hyperedge {
                        vertices: vec![
                            VertexRef::Internal(v),
                            VertexRef::Internal(local_idx(x, y, local_t + 1)),
                        ],
                        weight,
                    });
                }
                push_spatial_boundaries(v, x, y, d, &mut edges1, weight);
            }
        }
    }

    // Cross-boundary temporal edges: placed in piece 1.
    // remote_index = 0 refers to piece 0 (resolved at runtime).
    for y in 0..d - 1 {
        for x in 0..d - 1 {
            let piece0_local = local_idx(x, y, d - 1);
            let piece1_local = local_idx(x, y, 0);
            edges1.push(Hyperedge {
                vertices: vec![
                    VertexRef::External(0, piece0_local), // remote_index=0, not piece_id
                    VertexRef::Internal(piece1_local),
                ],
                weight,
            });
            boundary1.insert(piece1_local);
        }
    }

    let piece0 = GraphPiece::new(
        0,
        verts_per_piece,
        {
            let mut v: Vec<_> = boundary0.into_iter().collect();
            v.sort();
            v
        },
        edges0,
        0, // piece 0 has no external references
    );

    let mut piece1 = GraphPiece::new(
        1,
        verts_per_piece,
        {
            let mut v: Vec<_> = boundary1.into_iter().collect();
            v.sort();
            v
        },
        edges1,
        1, // piece 1 has 1 remote neighbor (piece 0)
    );

    // In this static test scenario, immediately resolve the remote slot.
    piece1.resolve_remote(0, 0); // remote[0] = piece_id 0

    (piece0, piece1)
}

// ---------------------------------------------------------------------------
// Reassembly: merge pieces back into a monolithic graph
// ---------------------------------------------------------------------------

/// Given a list of `GraphPiece`s (with all remotes resolved), resolve all
/// external references and rebuild a single `MonolithicGraph`.
///
/// The global vertex index for local vertex `i` of piece `p` is:
/// `offset[p] + i`, where `offset[p] = Σ_{q < p} piece[q].internal_vertices`.
///
/// Panics if any remote slot is unresolved.
pub fn reassemble(pieces: &[GraphPiece]) -> MonolithicGraph {
    // Build offset map: piece_id → global offset.
    let mut offsets: HashMap<PieceId, usize> = HashMap::new();
    let mut running = 0usize;
    for p in pieces {
        offsets.insert(p.piece_id, running);
        running += p.internal_vertices;
    }
    let vertex_count = running;

    let resolve = |vr: &VertexRef, piece: &GraphPiece| -> usize {
        match vr {
            VertexRef::Internal(i) => offsets[&piece.piece_id] + i,
            VertexRef::External(remote_ind, vertex_ind) => {
                let piece_id = piece
                    .get_remote_piece_id(*remote_ind)
                    .expect("reassemble called with unresolved remote slot");
                offsets[&piece_id] + vertex_ind
            }
        }
    };

    let mut edge_set: HashSet<(Vec<usize>, u64)> = HashSet::new();

    for p in pieces {
        for h in &p.hyperedges {
            let mut global_verts: Vec<usize> =
                h.vertices.iter().map(|vr| resolve(vr, p)).collect();
            global_verts.sort();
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

    /// Helper: build a GraphPiece for tests without tokio runtime concerns.
    /// Uses `GraphPiece::new` which initializes watch channels.
    fn make_test_piece(
        piece_id: PieceId,
        internal_vertices: usize,
        boundary_vertices: Vec<LocalVertexIndex>,
        hyperedges: Vec<Hyperedge>,
        remote_count: usize,
    ) -> GraphPiece {
        GraphPiece::new(piece_id, internal_vertices, boundary_vertices, hyperedges, remote_count)
    }

    /// Round-trip JSON serialization.
    #[test]
    fn test_json_round_trip() {
        let piece = make_test_piece(
            42,
            3,
            vec![2],
            vec![
                Hyperedge {
                    vertices: vec![VertexRef::Internal(0), VertexRef::Internal(1)],
                    weight: 1.5,
                },
                Hyperedge {
                    vertices: vec![VertexRef::Internal(2), VertexRef::External(0, 0)],
                    weight: 2.3,
                },
                Hyperedge {
                    vertices: vec![VertexRef::Internal(0)],
                    weight: 10.0,
                },
            ],
            1, // one remote neighbor
        );

        let json = piece.to_json().unwrap();
        let mut recovered = GraphPiece::from_json(&json).unwrap();
        recovered.init_runtime(); // rebuild watch channels
        assert_eq!(piece, recovered);
        assert_eq!(recovered.remote.len(), 1); // rebuilt correctly
    }

    /// Round-trip binary (bincode) serialization.
    #[test]
    fn test_binary_round_trip() {
        let piece = make_test_piece(
            0,
            5,
            vec![3, 4],
            vec![Hyperedge {
                vertices: vec![
                    VertexRef::Internal(0),
                    VertexRef::Internal(1),
                    VertexRef::External(0, 2),
                ],
                weight: 0.7,
            }],
            1,
        );

        let bytes = piece.to_bytes().unwrap();
        let mut recovered = GraphPiece::from_bytes(&bytes).unwrap();
        recovered.init_runtime();
        assert_eq!(piece, recovered);
    }

    /// Build d=3 surface code graph (3×3×6) and partition into two 3×3×3 pieces.
    /// Verify that the reassembled graph matches the monolithic one.
    #[test]
    fn test_partition_and_reassemble_d3() {
        let d = 3;
        let w = 1.0;
        let mono = build_surface_code_graph(d, 2 * d, w);
        let (p0, p1) = partition_surface_code(d, w);

        let expected_verts = d * (d - 1) * (d - 1);
        assert_eq!(p0.internal_vertices, expected_verts);
        assert_eq!(p1.internal_vertices, expected_verts);

        assert_eq!(p0.boundary_vertices.len(), (d - 1) * (d - 1));
        assert_eq!(p1.boundary_vertices.len(), (d - 1) * (d - 1));

        // piece 0: no remotes; piece 1: 1 remote, already resolved
        assert_eq!(p0.remote_count, 0);
        assert_eq!(p1.remote_count, 1);
        assert!(p1.all_remotes_resolved());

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

        assert_eq!(
            to_set(&mono.hyperedges),
            to_set(&reassembled.hyperedges),
            "Reassembled graph edge set differs from monolithic graph"
        );
    }

    /// Same test at d=5 for a larger case.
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

    /// Verify that external references in piece 1 correctly point to piece 0's
    /// boundary vertices (after resolving remote slots).
    #[test]
    fn test_external_refs_resolve_correctly() {
        let d = 3;
        let w = 1.0;
        let (p0, p1) = partition_surface_code(d, w);

        // Collect all External refs in piece 1, resolved to (piece_id, vertex_index).
        let ext_refs: Vec<(PieceId, LocalVertexIndex)> = p1
            .hyperedges
            .iter()
            .flat_map(|h| h.vertices.iter())
            .filter_map(|vr| p1.resolve_external(vr))
            .collect();

        for (pid, idx) in &ext_refs {
            assert_eq!(*pid, 0, "External ref should resolve to piece 0");
            assert!(
                *idx < p0.internal_vertices,
                "External ref index {} >= piece 0 vertex count {}",
                idx,
                p0.internal_vertices
            );
            assert!(
                p0.boundary_vertices.contains(idx),
                "External ref {} is not in piece 0's boundary set",
                idx
            );
        }

        let cross_edges: Vec<_> = p1
            .hyperedges
            .iter()
            .filter(|h| {
                h.vertices
                    .iter()
                    .any(|v| matches!(v, VertexRef::External(_, _)))
            })
            .collect();
        assert_eq!(cross_edges.len(), (d - 1) * (d - 1));
    }

    /// Verify piece 0 has NO external references (all internal).
    #[test]
    fn test_piece0_fully_internal() {
        let d = 4;
        let w = 1.0;
        let (p0, _) = partition_surface_code(d, w);

        assert_eq!(p0.remote_count, 0);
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

    /// Verify boundary vertex sets are consistent across pieces.
    #[test]
    fn test_boundary_consistency() {
        let d = 4;
        let w = 1.0;
        let (p0, p1) = partition_surface_code(d, w);

        let n2d = (d - 1) * (d - 1);

        for &bv in &p0.boundary_vertices {
            let local_t = bv / n2d;
            assert_eq!(local_t, d - 1, "Piece 0 boundary vertex not in last time layer");
        }

        for &bv in &p1.boundary_vertices {
            let local_t = bv / n2d;
            assert_eq!(local_t, 0, "Piece 1 boundary vertex not in first time layer");
        }

        assert_eq!(p0.boundary_vertices.len(), n2d);
        assert_eq!(p1.boundary_vertices.len(), n2d);
    }

    /// Test serialization of partitioned pieces to JSON.
    #[test]
    fn test_serialize_partitioned_pieces() {
        let d = 3;
        let w = 1.0;
        let (p0, p1) = partition_surface_code(d, w);

        let j0 = p0.to_json().unwrap();
        let j1 = p1.to_json().unwrap();

        let mut r0 = GraphPiece::from_json(&j0).unwrap();
        let mut r1 = GraphPiece::from_json(&j1).unwrap();
        r0.init_runtime();
        r1.init_runtime();

        assert_eq!(p0, r0);
        assert_eq!(p1, r1);
        assert_eq!(r0.remote.len(), 0);
        assert_eq!(r1.remote.len(), 1);

        eprintln!("Piece 0 JSON size: {} bytes", j0.len());
        eprintln!("Piece 1 JSON size: {} bytes", j1.len());
    }

    /// Test remote resolution lifecycle.
    #[test]
    fn test_remote_resolution_lifecycle() {
        let piece = make_test_piece(
            5,
            4,
            vec![0, 1],
            vec![
                Hyperedge {
                    vertices: vec![VertexRef::Internal(0), VertexRef::External(0, 3)],
                    weight: 1.0,
                },
                Hyperedge {
                    vertices: vec![VertexRef::Internal(1), VertexRef::External(1, 7)],
                    weight: 2.0,
                },
            ],
            2, // two remote neighbors
        );

        // Initially unresolved.
        assert!(!piece.all_remotes_resolved());
        assert_eq!(piece.get_remote_piece_id(0), None);
        assert_eq!(piece.get_remote_piece_id(1), None);
        assert_eq!(
            piece.resolve_external(&VertexRef::External(0, 3)),
            None
        );

        // First neighbor arrives.
        piece.resolve_remote(0, 10);
        assert_eq!(piece.get_remote_piece_id(0), Some(10));
        assert!(!piece.all_remotes_resolved()); // still waiting on remote[1]
        assert_eq!(
            piece.resolve_external(&VertexRef::External(0, 3)),
            Some((10, 3))
        );

        // Second neighbor arrives.
        piece.resolve_remote(1, 20);
        assert!(piece.all_remotes_resolved());
        assert_eq!(
            piece.resolve_external(&VertexRef::External(1, 7)),
            Some((20, 7))
        );
    }

    /// Demonstrate building and partitioning with a hyperedge (degree > 2).
    #[test]
    fn test_hyperedge_with_three_vertices() {
        let piece = make_test_piece(
            0,
            4,
            vec![3],
            vec![
                Hyperedge {
                    vertices: vec![
                        VertexRef::Internal(0),
                        VertexRef::Internal(1),
                        VertexRef::Internal(2),
                    ],
                    weight: 60.0,
                },
                Hyperedge {
                    vertices: vec![VertexRef::Internal(3), VertexRef::External(0, 0)],
                    weight: 100.0,
                },
            ],
            1,
        );

        let json = piece.to_json().unwrap();
        let mut recovered = GraphPiece::from_json(&json).unwrap();
        recovered.init_runtime();
        assert_eq!(piece, recovered);
        assert_eq!(piece.hyperedges[0].vertices.len(), 3);
    }
}