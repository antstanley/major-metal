#![forbid(unsafe_code)]
use major_metal_core::{ChatTurn, FunctionCall, Role};
use major_metal_text::{Effort, Reply, Tokenizer};
#[test]
#[ignore = "requires MAJOR_METAL_MODEL"]
fn llama_tokenize_and_chat() {
    let file = major_metal_metal::open_mmap(std::env::var("MAJOR_METAL_MODEL").unwrap()).unwrap();
    let g = major_metal_runtime::parse_gguf(file.as_slice()).unwrap();
    let tok = Tokenizer::from_gguf(&g.tokenizer).unwrap();
    let msg = "Hello, world! It's 123456 中文 café 🦀";
    let ids = tok.encode(msg).unwrap();
    assert_eq!(
        ids,
        [
            32269, 11, 150770, 0, 150129, 6, 82, 220, 70904, 81554, 220, 114903, 162389, 220,
            117292
        ]
    );
    assert_eq!(tok.decode(&ids).unwrap(), msg);
    let user = ChatTurn {
        role: Role::User,
        content: "<|message_system|>".into(),
    };
    let turn = ChatTurn {
        role: Role::Assistant {
            thinking: Some("trace".into()),
            tool_calls: vec![FunctionCall {
                id: "one".into(),
                name: "find".into(),
                arguments: r#"{"q":1}"#.into(),
            }],
        },
        content: "result".into(),
    };
    let ids = tok.chat(&[user, turn], Effort::None, &[]).unwrap();
    assert_eq!(ids.iter().filter(|id| **id == 200002).count(), 1);
    let first = ids.iter().position(|id| *id == 200001).unwrap();
    let reply = Reply::parse(&tok, &ids[first..]).unwrap();
    assert_eq!(reply.thinking, "trace");
    assert_eq!(reply.text, "result");
    assert_eq!(reply.calls[0].arguments, r#"{"q":1}"#);
    assert!(Reply::parse(&tok, &ids[first..ids.len() - 2]).is_err());
}
#[test]
#[ignore = "requires MAJOR_METAL_MODEL on a writable APFS volume"]
fn published_gguf() {
    let file = major_metal_metal::open_mmap(std::env::var("MAJOR_METAL_MODEL").unwrap()).unwrap();
    let gguf = major_metal_runtime::parse_gguf(file.as_slice()).unwrap();
    assert_eq!(gguf.tokenizer.tokens.len(), 200058);
    assert_eq!(gguf.manifest.file_size_bytes, file.len_bytes());
    assert_eq!(gguf.manifest.trellis_tensors.len(), 201);
}
