//! Compile-time version, git commit, and dev-build timestamp metadata for leaf hosts.

pub const VERSION: &str = env!("PLAYLESS_VERSION");
pub const BUILD_TIME: &str = env!("PLAYLESS_BUILD_TIME");
pub const GIT_SHA: &str = env!("PLAYLESS_GIT_SHA");
pub const IS_DEV_BUILD: bool = matches!(env!("PLAYLESS_IS_DEV").as_bytes(), b"true");
pub const BUILD_STAMP: &str = env!("PLAYLESS_BUILD_STAMP");

/// Returns the dev-build stamp for in-app / overlay display, or `None` for release builds.
pub const fn overlay_stamp() -> Option<&'static str> {
    if IS_DEV_BUILD {
        Some(BUILD_STAMP)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_stamp_contains_version_and_matches_channel() {
        assert!(!VERSION.is_empty());
        assert!(BUILD_STAMP.starts_with(&format!("v{VERSION}")));
        assert_eq!(BUILD_TIME.len(), 16);
        if IS_DEV_BUILD {
            assert!(BUILD_STAMP.contains("-dev · "));
            assert!(BUILD_STAMP.contains(BUILD_TIME));
            assert_eq!(overlay_stamp(), Some(BUILD_STAMP));
        } else {
            assert_eq!(BUILD_STAMP, format!("v{VERSION}"));
            assert_eq!(overlay_stamp(), None);
        }
    }
}
