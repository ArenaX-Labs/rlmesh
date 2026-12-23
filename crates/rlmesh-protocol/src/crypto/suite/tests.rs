use super::*;

#[test]
fn the_registry_names_ranks_and_sizes_the_classical_suite() {
    let classical = Suite::Classical;
    assert_eq!(classical.id(), CLASSICAL_ID);
    assert_eq!(classical.noise(), "Noise_IK_25519_ChaChaPoly_BLAKE2s");
    assert_eq!(classical.msg1_len(), 96);
    assert_eq!(classical.msg2_overhead(), 48);
    assert_eq!(classical.stability(), Stability::Stable);
    assert!(!classical.post_quantum());
    assert_eq!(Suite::from_id(1), Some(classical));
    for id in [0, 2, 3, 4, 5, 77, u32::MAX] {
        assert_eq!(Suite::from_id(id), None, "{id} is reserved or unknown");
    }
    assert!(Suite::BUILT.windows(2).all(|w| w[0].id() < w[1].id()));
    let ranks: Vec<u16> = Suite::BUILT.iter().map(|s| s.rank()).collect();
    let mut distinct = ranks.clone();
    distinct.dedup();
    assert_eq!(ranks.len(), distinct.len(), "no two suites share a rank");
}

#[cfg(not(feature = "x25519-mlkem768-experimental"))]
#[test]
fn the_experimental_suite_in_a_build_without_it_is_refused_as_not_in_this_build() {
    for name in [
        " X25519-MLKEM768-HFS-EXPERIMENTAL ",
        "Noise_IKhfs_25519+MLKEM768_ChaChaPoly_BLAKE2s",
    ] {
        let err = Suites::parse(&format!("classical,{name}")).unwrap_err();
        assert_eq!(
            err,
            SuiteError::NotBuilt("x25519-mlkem768-hfs-experimental")
        );
        let text = err.to_string();
        for part in [
            "\"x25519-mlkem768-hfs-experimental\" is not in this build",
            "x25519-mlkem768-experimental",
            "this build has classical",
        ] {
            assert!(text.contains(part), "{text}");
        }
    }
}

#[test]
fn a_list_parses_by_name_any_case_and_never_from_an_unknown_name() {
    assert_eq!(Suites::parse("classical").unwrap(), Suites::default());
    assert_eq!(
        Suites::parse(" Classical , NOISE_IK_25519_CHACHAPOLY_BLAKE2S,").unwrap(),
        Suites::default()
    );
    let err = Suites::parse("classical,quantum").unwrap_err();
    assert_eq!(err, SuiteError::Unknown("quantum".into()));
    assert!(
        err.to_string().contains("this build has classical"),
        "{err}"
    );
    assert_eq!(Suites::parse(" , "), Err(SuiteError::Empty));
    assert_eq!(Suites::default().ids(), [1]);
}

#[test]
fn an_offer_must_be_canonical_and_hold_the_choice() {
    assert_eq!(check_offer(1, &[1]), Ok(()));
    assert_eq!(check_offer(1, &[1, 77]), Ok(()), "unknown ids pass");
    assert_eq!(check_offer(0, &[1]), Err(OfferError::Unset));
    assert_eq!(check_offer(1, &[]), Err(OfferError::Empty));
    for offer in [&[1, 1][..], &[77, 1], &[0, 1]] {
        assert_eq!(
            check_offer(1, offer),
            Err(OfferError::NotCanonical(offer.to_vec())),
            "{offer:?}"
        );
    }
    let nine: Vec<u32> = (1..=9).collect();
    assert_eq!(check_offer(1, &nine), Err(OfferError::TooMany(9)));
    assert_eq!(check_offer(1, &(1..=8).collect::<Vec<_>>()), Ok(()));
    assert!(matches!(
        check_offer(77, &[1]),
        Err(OfferError::NotOffered { chosen: 77, .. })
    ));
}

#[test]
fn the_best_common_suite_ignores_ids_this_build_does_not_know() {
    let allowed = Suites::default();
    assert_eq!(best_common(&[1], &allowed), Some(Suite::Classical));
    assert_eq!(best_common(&[1, 2, 77], &allowed), Some(Suite::Classical));
    assert_eq!(best_common(&[2, 77], &allowed), None);
    assert_eq!(describe_ids(&[1, 77]), "[classical, suite 77]");
}

#[test]
fn a_classical_list_runs_at_either_payload_level() {
    for encrypted in [false, true] {
        assert_eq!(check_policy(&Suites::default(), encrypted, false), Ok(()));
    }
}
