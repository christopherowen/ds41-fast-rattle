#[no_mangle]
pub extern "C" fn session(kind: u32) -> ffi::Ds41GrammarHooks {
    let ty = |name:&str| ("type".to_string(), JsonVal::Str(name.to_string()));
    let spec = JsonVal::Obj(match kind {
        0 | 2 | 3 | 5 | 6 => vec![ty("array"), ("items".into(), JsonVal::Obj(vec![ty("boolean")])),
                ("minItems".into(), JsonVal::Num("1".into())), ("maxItems".into(), JsonVal::Num("1".into()))],
        1 => vec![ty("number")],
        4 => vec![ty("object"), ("properties".into(), JsonVal::Obj(vec![])),
                  ("additionalProperties".into(), JsonVal::Bool(false))],
        _ => unreachable!(),
    });
    let words = [(31,"["),(32,"1"),(63,"2"),(64,"true"),(65,"x"),(95,"false"),(96,"]"),
                 (100,"</think>"),(12,"}"),(127,"{")];
    let tokens = words.iter().filter(|(n,_)| (kind!=6 || *n!=31) && ((kind!=3 && kind!=5) || (*n!=64 && *n!=95)))
        .map(|(id,s)| (*id,s.as_bytes().to_vec())).collect();
    let vocab=Arc::new(VocabTrie::from_tokens(tokens,128,Some(1)));
    let until=if kind==2 || kind==5 { Some(100) } else { None };
    let compiled=CompiledSchema::compile_value(&spec).unwrap();
    SchemaSession::new(Arc::new(compiled.into_mask(vocab,until))).into_c_hooks().0
}
