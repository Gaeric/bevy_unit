//! View-dependent forward shading on top of the common compute-baked textures.
use clap::ValueEnum;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Baseline,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Args;
    use clap::Parser;

    #[test]
    fn forward_defaults_and_explicit_fallbacks() {
        assert_eq!(
            Args::try_parse_from(["demo"]).unwrap().stage,
            Stage::Baseline
        );
        for fallback in ["--raytracing", "--extended"] {
            assert!(Args::try_parse_from(["demo", fallback]).is_ok());
            assert!(Args::try_parse_from(["demo", fallback, "--stage", "baseline"]).is_err());
        }
        assert!(Args::try_parse_from(["demo", "--light", "--backlight"]).is_err());
    }
}
