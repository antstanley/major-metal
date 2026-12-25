//! Shared safety limits and fixed dimensions of the Inkling text profile.

/// Accepted GGUF binary version.
pub const GGUF_VERSION_REQUIRED: u32 = 3;
/// Maximum tensor directory entries parsed from one file.
pub const GGUF_TENSORS_MAX: u32 = 8192;
/// Maximum metadata KV entries parsed from one file.
pub const GGUF_KV_PAIRS_MAX: u32 = 4096;
/// Maximum single GGUF metadata string length.
pub const GGUF_STRING_BYTES_MAX: u64 = 1_048_576;
/// Maximum JSON header length in an `FV51MAC1` container.
pub const FV51_HEADER_BYTES_MAX: u64 = 1_048_576;
/// Maximum tensor entries in an `FV51MAC1` container.
pub const FV51_ENTRIES_MAX: u32 = 2048;
/// Maximum tensor name length in an `FV51MAC1` container.
pub const FV51_NAME_BYTES_MAX: u32 = 96;
/// Fixed start of tensor data in an `FV51MAC1` container.
pub const FV51_DATA_OFFSET_BYTES: u64 = 4_194_304;
/// Minimum trellis bits per four-weight step.
pub const FV51_RATE_MIN: u32 = 4;
/// Maximum trellis bits per four-weight step.
pub const FV51_RATE_MAX: u32 = 8;
/// Largest entry of `abs(Q * transpose(Q) - I)` for an FV51 mixing matrix.
pub const FV51_ORTHOGONALITY_MAX: f64 = 1e-3;
/// Controls copied at load because the kernels read them in another order.
pub const FV51_CONVERTED_BYTES: u64 = 1_703_936;
/// Output rows owned by one SIMD group of the FV51 projection kernels.
pub const FV51_TILE_ROWS: u32 = 32;
/// Input rows that share one decode in the tiled FV51 projection kernel.
pub const FV51_SHARED_ROWS: u32 = 8;
/// Rows of the 4-bit, 3-bit, trellis and plain FV51 embedding tables.
pub const FV51_EMBED_ROWS: [u32; 4] = [16_384, 32_768, 150_848, 58];
/// Rows of the 4-bit, 3-bit, trellis and plain FV51 output tables.
pub const FV51_HEAD_ROWS: [u32; 4] = [32_768, 65_536, 101_696, 58];
/// Bytes in one FV51 lookup table of 1024 four-weight entries.
pub const FV51_LUT_BYTES: u64 = 4096;
/// Maximum `tokenizer.json` size.
pub const TOKENIZER_JSON_BYTES_MAX: u64 = 67_108_864;
/// Maximum `trellis.weight_names` entries.
pub const TRELLIS_TENSORS_MAX: u32 = 512;
/// Valid trellis tile bit rates.
pub const TRELLIS_BIT_RATE_MIN: u8 = 1;
/// Maximum variable-rate LM head groups.
pub const TRELLIS_HEAD_GROUPS_MAX: u32 = 8;
/// Minimum unified RAM kept free for macOS.
pub const MEM_OS_RESERVE_BYTES_MIN: u64 = 1_073_741_824;
/// Fixed Metal driver and pipeline state reserve subtracted from working-set cap.
pub const MEM_METAL_RUNTIME_RESERVE_BYTES: u64 = 134_217_728;
/// Maximum single vocabulary token length.
pub const BPE_TOKEN_BYTES_MAX: u64 = 4096;
/// Explicit loop bound per pre-tokenized piece.
pub const BPE_MERGE_STEPS_MAX: u32 = 65536;
/// Maximum nested metadata array depth.
pub const GGUF_ARRAY_DEPTH_MAX: u32 = 8;
/// Maximum items per metadata array.
pub const GGUF_ARRAY_ITEMS_MAX: u32 = 1_048_576;
/// Engine ceiling for static plus dynamic threadgroup memory.
pub const METAL_THREADGROUP_BYTES_MAX: u64 = 32_768;
/// Maximum direct buffer slots per dispatch.
pub const METAL_BUFFER_BINDINGS_MAX: u32 = 31;
/// Maximum pipelined greedy decode command buffers in flight.
pub const METAL_INFLIGHT_CMDBUFS_MAX: u32 = 2;
/// Maximum concurrent continuous-batching decode lanes.
pub const BATCH_LANES_MAX: u8 = 16;
/// Token-tile cutoff dispatching `k_trellis_mm_moe_simt`.
pub const MOE_TILE_SIMT_THRESHOLD: u32 = 16;
/// First 5 Hadamard butterfly stages executed register-only via `simd_shuffle_xor`.
pub const FWHT_SIMD_RADIX: u32 = 32;
/// Maximum nonzero top-k request. A disabled filter uses the bounded unpadded vocabulary..
pub const SAMPLER_TOP_K_MAX: u32 = 1024;
/// Valid LoopCD contrastive decoding weight range.
pub const LOOPCD_OMEGA_MIN: f32 = 0.0;
/// Maximum tolerated logit delta on short prefill parity tests.
pub const PARITY_MAX_LOGIT_DIFF_F32: f32 = 0.05;
/// Maximum tolerated KL divergence on reference parity dumps.
pub const PARITY_MAX_KL_DIVERGENCE: f32 = 0.01;
/// Lazy KV buffer growth quantum.
pub const KV_GROW_STEP_TOKENS: u64 = 64;
/// Fixed sliding-window ring length.
pub const KV_SWA_WINDOW_TOKENS: u64 = 1024;
/// `128` nibbles packed into `64` bytes plus `4` bytes of scale metadata.
pub const KV_WHT4_ROW_BYTES: u64 = 68;
/// Tokens per `KvPageWht2` page.
pub const SPARSE_PAGE_TOKENS: u64 = 128;
/// Independent page lists in the two-stage exact Top-K.
pub const SPARSE_SPLITS: u32 = 32;
/// One WHT-KV4 key and value mean per page and head.
pub const CENTROID_BYTES: u64 = 2 * KV_WHT4_ROW_BYTES;
/// Separate code planes, eight f32 scales, optional K/V means and IVF labels.
pub const fn card_bytes(centroids: bool, ivf: bool) -> u64 {
    8 * (32 + 4) + if centroids { CENTROID_BYTES } else { 0 } + if ivf { 16 } else { 0 }
}
/// Default far pages attended per global head.
pub const SPARSE_TOP_K_PAGES_DEFAULT: u32 = 64;
/// Hard upper bound on selected far pages per head.
pub const SPARSE_TOP_K_PAGES_MAX: u32 = 256;
/// Leading sink/header pages always attended.
pub const SPARSE_PIN_HEADER_PAGES: u32 = 2;
/// Maximum IVF cluster count.
pub const EMEANS_CLUSTERS_MAX: u32 = 1024;
/// Maximum IVF clusters probed per decode step.
pub const EMEANS_NPROBE_MAX: u32 = 128;
/// Fixed header and on-disk alignment independent of host page size.
pub const IKV_HEADER_BYTES: u64 = 4096;
/// Leading sink tokens stripped during offline `pack`.
pub const IKV_BOS_STRIP_DEFAULT: u32 = 8;
/// Maximum UTF-8 cartridge label byte length.
pub const IKV_LABEL_BYTES_MAX: u64 = 256;
/// Maximum leading tokens removed at pack time.
pub const IKV_BOS_STRIP_MAX: u32 = 64;
/// Accepted `IRX1` binary router index version.
pub const IRX_VERSION_REQUIRED: u32 = 1;
/// Upper character bound per Markdown passage region.
pub const ROUTER_PASSAGE_CHARS_MAX: u32 = 4096;
/// Exact bit width of the `u128` uncovered-term coverage mask.
pub const ROUTER_QUERY_TERMS_MAX: u32 = 128;
/// Hard upper bound on dynamic chunks stitched per query.
pub const ROUTER_TOP_CHUNKS_MAX: u32 = 12;
/// Minimum uncovered query IDF share required to add a second complementary chunk.
pub const ROUTER_COMPLEMENTARY_IDF_GATE_PCT: u32 = 14;
/// Capacity per head and global slot.
pub const SLAB_PAGES_MIN: u32 = 64;
/// Maximum chunk descriptors in `PagedChunkDesc` table per query.
pub const SLAB_ACTIVE_CHUNKS_MAX: u32 = 16;
/// Fixed bounded I/O staging buffer when reading `.ikv` chunks from NVMe.
pub const POOL_STAGING_RING_BYTES: u64 = 67_108_864;
/// Maximum examined postings per query.
pub const ROUTER_POSTINGS_MAX: u32 = 1_048_576;
/// Maximum HTTP request header block size.
pub const HTTP_HEADER_BYTES_MAX: u64 = 65_536;
/// Maximum HTTP JSON request body.
pub const HTTP_BODY_BYTES_MAX: u64 = 16_777_216;
/// Maximum concurrent open TCP and QUIC connections.
pub const HTTP_CONNS_MAX: u32 = 64;
/// Maximum queued inference requests awaiting a free batch lane.
pub const HTTP_QUEUE_DEPTH_MAX: u32 = 32;
/// Socket header/body read timeout.
pub const HTTP_READ_TIMEOUT_MS: u64 = 30_000;
/// SSE comment heartbeat interval during long prefills.
pub const HTTP_SSE_KEEPALIVE_MS: u64 = 15_000;
/// Maximum local `-f` prompt file size.
pub const CLI_PROMPT_FILE_BYTES_MAX: u64 = 67_108_864;
/// Hard upper bound on requested `max_tokens` per request.
pub const GENERATE_MAX_TOKENS_CAP: u64 = 65_536;
/// Maximum wait for a blocked write.
pub const HTTP_WRITE_TIMEOUT_MS: u64 = 30_000;
/// Maximum wait for a lane.
pub const HTTP_QUEUE_TIMEOUT_MS: u64 = 30_000;
/// Maximum JSON nesting depth.
pub const HTTP_JSON_DEPTH_MAX: u32 = 64;
/// Maximum function definitions per request.
pub const HTTP_TOOL_COUNT_MAX: u32 = 128;
/// Maximum buffered JSON response or individual SSE event.
pub const HTTP_OUTPUT_BYTES_MAX: u64 = 16_777_216;
/// Maximum concurrent HTTP/2 request streams per TCP connection.
pub const HTTP2_MAX_CONCURRENT_STREAMS: u32 = 8;
/// Maximum concurrent bidirectional HTTP/3 request streams per QUIC connection.
pub const HTTP3_MAX_CONCURRENT_STREAMS: u32 = 8;
/// QUIC transport idle timeout and maximum time an HTTP/3 connection may stay open with no
/// active request. Keep-alive pings are sent every third of this value.
pub const HTTP3_IDLE_TIMEOUT_MS: u64 = HTTP_READ_TIMEOUT_MS;
/// Maximum TLS PEM certificate or private key file size.
pub const TLS_PEM_BYTES_MAX: u64 = 1_048_576;
/// Maximum GitHub release metadata JSON payload read by `update`.
pub const UPDATE_METADATA_BYTES_MAX: u64 = 1_048_576;
/// Maximum BLAKE3 checksum file size read by `update`.
pub const UPDATE_CHECKSUM_BYTES_MAX: u64 = 4_096;
/// Maximum release binary size downloaded by `update`.
pub const UPDATE_BINARY_BYTES_MAX: u64 = 134_217_728;
/// Maximum release assets scanned in one GitHub release response.
pub const UPDATE_ASSETS_MAX: u32 = 64;

pub const SLAB_PAGES_MAX: u32 = 1024;
/// Two pinned pages and up to nine local pages, including a partial last page.
pub const SLAB_RESERVED_PAGES: u32 = 11;
pub const U3_ROW_BYTES: u64 = 52;
pub const TRELLIS_BIT_RATE_MAX: u8 = 4;
pub const LOOPCD_OMEGA_MAX: f32 = 2.0;
pub const LAYERS: u32 = 24;
pub const EXECUTIONS: u32 = 48;
/// Raw K, V, attention output and expert output channels per causal convolution.
pub const CONV_CHANNELS: u64 = 2 * 1024 + 2 * 2304;
pub const CONV_FRAME_BYTES: u64 = CONV_CHANNELS * 4 * EXECUTIONS as u64;
pub const SWA_SLOTS: u32 = 40;
pub const GLOBAL_SLOTS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const HEADS: u32 = 24;
pub const KV_HEADS: u32 = 8;
pub const EMBEDDING: u32 = 2304;
pub const EXPERTS: u32 = 128;
pub const ACTIVE_EXPERTS: u32 = 8;
pub const EXPERT_DIM: u32 = 1152;
pub const VOCAB: u32 = 200058;
pub const PADDED_VOCAB: u32 = 201024;
pub const TRELLIS_WEIGHTS: u32 = 201;
pub const CONTEXT_TOKENS_MAX: u64 = 1_048_576;
pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;
