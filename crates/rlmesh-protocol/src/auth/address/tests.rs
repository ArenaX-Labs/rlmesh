use super::*;
use crate::crypto::testing::TestRng;

#[test]
fn an_address_key_round_trips_and_derives_the_local_device() {
    let identity = HostIdentity::generate(&mut TestRng::new(4)).expect("identity");
    let key = AddressKey::of(&identity);
    assert_eq!(key.to_string().parse::<AddressKey>(), Ok(key.clone()));
    assert_eq!(
        key.credential().device_public(),
        &identity.local_public(),
        "a holder derives the local device's key"
    );
    assert!(format!("{key:?}").len() < 20, "never logged");
    assert_eq!(
        "nope".parse::<AddressKey>(),
        Err(AddressKeyError::Malformed)
    );
}

#[test]
fn a_link_password_is_the_base32_of_the_secrets_derived_key() {
    let derived = crate::crypto::lp::kdf(&[1; 32], LINK_LABEL, &[]).expect("kdf");
    assert_eq!(*link_password(&[1; 32]), base32(&derived));
    assert_ne!(*link_password(&[1; 32]), *link_password(&[2; 32]));
    let identity = HostIdentity::generate(&mut TestRng::new(4)).expect("identity");
    assert_eq!(
        *AddressKey::of(&identity).link_password(),
        *link_password(identity.local_secret())
    );
}

#[test]
fn base32_refuses_a_last_character_with_padding_bits_set() {
    let text = base32(&[0; 32]);
    assert_eq!(unbase32(&text), Some([0; 32]));
    let padded = format!("{}b", &text[..51]);
    assert_eq!(unbase32(&padded), None);
}

#[test]
fn an_address_keys_debug_output_never_shows_its_secret() {
    let identity = HostIdentity::generate(&mut TestRng::new(4)).expect("identity");
    let key = AddressKey::of(&identity);
    crate::crypto::assert_redacted(&key, identity.local_secret());
    assert!(!format!("{key:?}").contains(&base32(identity.local_secret())));
}

fn base() -> String {
    format!("{}.{}", base32(&[1; 32]), base32(&[2; 32]))
}

fn value(bytes: &[u8]) -> String {
    encode_value(bytes)
}

#[test]
fn a_key_with_unknown_non_critical_extensions_parses_and_keeps_their_text() {
    let relay = value(b"[::1]:7447");
    for text in [
        format!("{}.nzz", base()),
        format!("{}.naa{relay}.nzz{}", base(), value(b"lab.example:7447")),
        format!("{}.n22{}", base(), value(&[7; 160])),
    ] {
        let key: AddressKey = text.parse().expect(&text);
        assert_eq!(key.to_string(), text, "display keeps the canonical text");
        assert_eq!(key.to_string().parse::<AddressKey>(), Ok(key.clone()));
        assert!(key.extensions().iter().all(|e| !e.critical()));
    }
    let key: AddressKey = format!("{}.naa{relay}", base()).parse().unwrap();
    assert_eq!(key.extensions()[0].tag(), "aa");
    assert_eq!(&key.extensions()[0].value()[..], b"[::1]:7447");
    let plain: AddressKey = base().parse().unwrap();
    assert_ne!(key, plain, "extensions take part in equality");
    assert_eq!(
        key.credential().device_public(),
        plain.credential().device_public()
    );
}

#[test]
fn a_key_with_an_unknown_critical_extension_is_refused_by_its_tag() {
    let err = format!("{}.naa.crl{}", base(), value(b"tenant-a"))
        .parse::<AddressKey>()
        .unwrap_err();
    assert_eq!(err, AddressKeyError::UnknownCritical { tag: "rl".into() });
    assert!(err.to_string().contains("\"rl\""), "{err}");
    assert!(
        !err.to_string().contains(&value(b"tenant-a")),
        "never the value"
    );
}

#[test]
fn a_non_canonical_extension_is_refused() {
    let v = value(b"x");
    for (text, field) in [
        (format!("{}.nbb.naa", base()), 2),
        (format!("{}.naa.naa", base()), 2),
        (format!("{}.caa.naa", base()), 2),
        (format!("{}.xaa", base()), 1),
        (format!("{}.n", base()), 1),
        (format!("{}.nA1", base()), 1),
        (format!("{}.naa{}", base(), v.to_uppercase()), 1),
        (format!("{}.naa{v}a", base()), 1),
        (format!("{}.naab", base()), 1),
        (format!("{}.naa=", base()), 1),
        (format!("{}.", base()), 1),
        (format!("{}..naa", base()), 1),
    ] {
        match text.parse::<AddressKey>() {
            Err(AddressKeyError::Extension { field: f, .. }) => assert_eq!(f, field, "{text}"),
            other => panic!("{text}: {other:?}"),
        }
    }
}

#[test]
fn a_key_over_the_bounds_is_refused() {
    let nine: String = (0..9)
        .map(|i| format!(".n{}a", char::from(b'a' + i)))
        .collect();
    assert_eq!(
        format!("{}{nine}", base()).parse::<AddressKey>(),
        Err(AddressKeyError::TooLong("more than 8 extension fields"))
    );
    let eight: String = (0..8)
        .map(|i| format!(".n{}a", char::from(b'a' + i)))
        .collect();
    assert!(format!("{}{eight}", base()).parse::<AddressKey>().is_ok());
    let long = value(&[9; 161]);
    assert!(matches!(
        format!("{}.naa{long}", base()).parse::<AddressKey>(),
        Err(AddressKeyError::Extension { field: 1, .. })
    ));
    let full: String = (0..4)
        .map(|i| format!(".n{}a{}", char::from(b'a' + i), value(&[3; 160])))
        .collect();
    let text = format!("{}{full}", base());
    assert!(text.len() > MAX_KEY_TEXT);
    assert_eq!(
        text.parse::<AddressKey>(),
        Err(AddressKeyError::TooLong("over 1024 characters"))
    );
    let fits: String = (0..3)
        .map(|i| format!(".n{}a{}", char::from(b'a' + i), value(&[3; 160])))
        .collect();
    assert!(format!("{}{fits}", base()).parse::<AddressKey>().is_ok());
}

#[test]
fn an_extensions_debug_output_never_shows_its_value() {
    let secret = value(b"short");
    let key: AddressKey = format!("{}.naa{secret}", base()).parse().unwrap();
    assert!(!format!("{key:?}").contains(&secret));
    assert!(!format!("{:?}", key.extensions()).contains(&secret));
}

#[test]
fn an_address_key_has_one_spelling_and_an_uppercase_one_is_refused() {
    let text = base();
    let key: AddressKey = text.parse().expect("lowercase");
    assert_eq!(key.to_string(), text);
    let (secret, host) = text.split_once('.').unwrap();
    for alias in [
        text.to_uppercase(),
        format!("{}.{host}", secret.to_uppercase()),
        format!("{secret}.{}", host.to_uppercase()),
        format!("{}{}.{host}", &secret[..1].to_uppercase(), &secret[1..]),
    ] {
        let err = alias.parse::<AddressKey>().unwrap_err();
        assert_eq!(err, AddressKeyError::NotAsPrinted, "{alias}");
        assert!(err.to_string().contains("exactly as printed"));
    }
    let padded = format!("{}b.{host}", &secret[..51]);
    assert_eq!(
        padded.parse::<AddressKey>(),
        Err(AddressKeyError::Malformed),
        "padding bits set"
    );
}
