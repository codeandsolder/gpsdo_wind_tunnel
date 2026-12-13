use gpsdo_wind_tunnel::{
    metrics::stability,
    noise::{Ou, OuStep, normal},
};

#[test]
fn ou_stationary_variance_and_correlation() {
    let mut ou = Ou::default();
    let step = OuStep::new(1.0, 3.0);
    let mut ss = 0.0;
    let mut cross = 0.0;
    let mut last = 0.0;
    for i in 0..100_000 {
        let x = ou.advance(2.0, step, || normal(17, 2, 0, i));
        if i > 0 {
            ss = f64::mul_add(x, x, ss);
            cross = f64::mul_add(x, last, cross);
        }
        last = x;
    }
    assert!((ss / 99999.0 - 4.0).abs() < 0.15);
    assert!((cross / ss - (-1.0_f64 / 3.0).exp()).abs() < 0.02);
}

#[test]
fn integrated_frequency_noise_matches_continuous_time_allan_variance() -> Result<(), String> {
    use gpsdo_wind_tunnel::noise::{IntegratedOu, IntegratedOuStep, random_walk_interval};
    let mut ou = IntegratedOu::default();
    let mut x = 0.0;
    let mut rw = 0.0;
    let mut rw_phase = 0.0;
    let mut ou_phase = vec![0.0];
    let mut brownian_phase = vec![0.0];
    let dt = 2.0;
    let tau = 0.7;
    let step = IntegratedOuStep::new(dt, tau);
    for i in 0..100_000 {
        let z = |key| normal(314, key, 0, i);
        let sample = ou.advance(1.0, step, |i| z(i as u64));
        x = f64::mul_add(sample.mean, dt, x);
        ou_phase.push(x);
        let sample = random_walk_interval(rw, 1.0, dt, [z(3), z(4)]);
        rw = sample.endpoint;
        rw_phase = sample.mean.mul_add(dt, rw_phase);
        brownian_phase.push(rw_phase);
    }
    for m in [1_usize, 5, 20] {
        let interval = f64::from(u32::try_from(m).map_err(|e| e.to_string())?) * dt;
        let r = interval / tau;
        let expected =
            (4.0f64.mul_add((-r).exp(), 2.0f64.mul_add(r, -3.0)) - (-2.0 * r).exp()) / r.powi(2);
        let actual = stability(&ou_phase, dt, m)
            .ok_or("missing OU stability")?
            .overlapping_adev
            .powi(2);
        assert!(
            (actual / expected - 1.0).abs() < 0.05,
            "OU {interval}: {actual} vs {expected}"
        );
        let actual = stability(&brownian_phase, dt, m)
            .ok_or("missing RW stability")?
            .overlapping_adev
            .powi(2);
        assert!(
            (actual / (interval / 3.0) - 1.0).abs() < 0.05,
            "RW {interval}: {actual}"
        );
    }
    let mut long = IntegratedOu::default();
    let step = IntegratedOuStep::new(0.01, 1e12);
    for i in 0..100 {
        let s = long.advance(1.0, step, |index| match index {
            0 => 0.0,
            1 => normal(1, 1, 1, i),
            _ => normal(2, 2, 2, i),
        });
        assert!(s.mean.is_finite() && s.endpoint.is_finite());
    }
    Ok(())
}

#[test]
fn prepared_random_stream_preserves_frozen_seed_channel_source_samples() {
    use gpsdo_wind_tunnel::noise::{ChannelKey, RandomEpoch, uniform};
    // Values captured from the pre-preparation stateless stream mapping.
    // Uniform values are exact; Gaussian transcendental rounding may vary.
    let cases = [
        (
            0_u64,
            0,
            0,
            0,
            0x3fed_191f_18a9_b79b,
            -0.372_462_638_049_697,
        ),
        (
            71_u64,
            14,
            1,
            100,
            0x3fee_df71_ad01_17e3,
            -0.266_588_421_266_908_1,
        ),
        (
            99_u64,
            15,
            (1_u64 << 32) + 7,
            u64::MAX,
            0x3fe8_b932_15c8_db93,
            0.610_587_611_729_886,
        ),
        (
            u64::MAX,
            17,
            0xfedc_ba98_7654_3210,
            1_234_567,
            0x3fe2_326f_f227_0395,
            1.044_412_992_104_024,
        ),
    ];
    for (seed, source, channel, sample, bits, gaussian) in cases {
        let stream = RandomEpoch::new(seed, sample).stream(ChannelKey::new(channel));
        assert_eq!(stream.uniform(source).to_bits(), bits);
        assert_eq!(uniform(seed, source, channel, sample).to_bits(), bits);
        assert!((stream.normal(source) - gaussian).abs() < 1e-14);
    }
}

#[test]
fn quantization_works_without_representable_integer_code_coordinate() {
    use gpsdo_wind_tunnel::noise::quantize;
    assert!((quantize(1e300, 1e-300) / 1e300 - 1.0).abs() < 1e-15);
    assert!((quantize(-1e300, 1e-300) / -1e300 - 1.0).abs() < 1e-15);
    assert!((quantize(1.25, 0.5) - 1.5).abs() < 1e-15);
    assert!((quantize(-1.25, 0.5) + 1.5).abs() < 1e-15);
    assert!(quantize(0.1, 0.5).abs() < f64::MIN_POSITIVE);
}

#[test]
fn fixed_ou_transitions_preserve_state_and_do_not_draw_disabled_noise() {
    use gpsdo_wind_tunnel::noise::{IntegratedOu, IntegratedOuStep, Ou, OuStep};
    let step = OuStep::new(1.0, 2.0);
    let mut ou = Ou::default();
    let mut draws = 0;
    let first = ou.advance(2.0, step, || {
        draws += 1;
        0.5
    });
    assert!((first - 1.0).abs() < 1e-14);
    let next = ou.advance(0.0, step, || {
        draws += 1;
        100.0
    });
    assert!((next - (-0.5_f64).exp()).abs() < 1e-14);
    assert_eq!(draws, 1);

    let step = IntegratedOuStep::new(1.0, 2.0);
    let mut ou = IntegratedOu::default();
    let mut initialized = 0;
    let mut draw = |index| {
        if index == 0 {
            initialized += 1;
        }
        1.0
    };
    let _ = ou.advance(1.0, step, &mut draw);
    let _ = ou.advance(1.0, step, &mut draw);
    assert_eq!(initialized, 1);
    let mut zero = IntegratedOu::default();
    let value = zero.advance(0.0, step, |_| panic!("disabled noise must not sample"));
    assert!(value.endpoint.abs() < f64::MIN_POSITIVE);
    assert!(value.mean.abs() < f64::MIN_POSITIVE);
}

#[test]
fn integrated_ou_preserves_representable_innovations_when_variance_underflows() {
    use gpsdo_wind_tunnel::noise::{IntegratedOu, IntegratedOuStep, Ou, OuStep};
    let mut ou = Ou::default();
    let step = OuStep::new(1e-200, 1e200);
    let _ = ou.advance(1.0, step, || 0.0);
    let innovation = ou.advance(1.0, step, || 1.0);
    assert!((innovation / 1e-200 - 2.0_f64.sqrt()).abs() < 1e-14);

    let mut ou = IntegratedOu::default();
    let slow = IntegratedOuStep::new(1e-200, 1e200);
    let x = ou.advance(1.0, slow, |index| if index == 2 { 1.0 } else { 0.0 });
    assert!((x.mean / 1e-200 - (1.0_f64 / 6.0).sqrt()).abs() < 1e-14);
    let fast = IntegratedOuStep::new(1e200, 1e-200);
    let mut ou = IntegratedOu::default();
    let x = ou.advance(1.0, fast, |index| if index == 2 { 1.0 } else { 0.0 });
    assert!((x.mean / 1e-200 - 2.0_f64.sqrt()).abs() < 1e-14);
}
