// The original's code for prompts and tokens as a crate, for tests/tokens_diff.rs and tests/chat_diff.rs. Put it beside
// copies of tokenizer1214.rs, encoding1214.rs and dsml_parser.rs from ds41-fast's front/src, at the commit in
// upstreams.json.
pub mod dsml_parser;
pub mod encoding1214;
pub mod tokenizer1214;

pub const EOS_TOKEN_ID: i32 = 1;
pub const VOCAB_SIZE: i32 = 129_280;

pub fn push_json_escaped(_: &mut String, _: &str) {
    unimplemented!()
}

pub mod json_schema {
    // Keeps what the original gives to its grammars.
    pub struct VocabTrie(pub Vec<(u32, Vec<u8>)>, pub usize);

    impl VocabTrie {
        pub fn from_tokens(entries: Vec<(u32, Vec<u8>)>, size: usize, _: Option<u32>) -> Self {
            VocabTrie(entries, size)
        }
    }
}
