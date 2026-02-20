# Stream Decoder for MWPF
wip :)


mwpf-stream/
├── Cargo.toml
├── src/
│   ├── lib.rs            
│   ├── graph_piece.rs    ← module: data structures
│   └── bin/
│       └── partition_dem.rs  ← binary crate (CLI tool)


## Cross-boundary edge placement
"Hyperedges cross the boundary reference external vertices"
"External VertexRef: a vertex in another (possibly-not-yet-received) piece" 

Piece 0                              Piece 1
┌──────────────┐                    ┌──────────────┐
│         v5 ──┼──── edge e ────────┼── v0         │
│  (Internal)  │                    │  (Internal)  │
└──────────────┘                    └──────────────┘

Edge e touches vertices in both pieces.
Where does it live?

### One-sided
Edge is stored in one piece only. The other piece has no record of it.
    Piece 0: (nothing)
    Piece 1: { External(0, 5), Internal(0) }        // Internal vert 0 of Piece 1 connects externally to Piece 0's vert 5

### Mutual
Edge stored in both pieces, each from their own perspective
    Piece 0: { Internal(5), External(1, 0) }
    Piece 1: { External(0, 5), Internal(0) }



