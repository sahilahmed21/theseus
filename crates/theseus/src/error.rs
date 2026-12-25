//! One error type; each kind has the exit code of ARCHITECTURE section 4.1.

#[derive(Debug)]
pub enum Error {
    /// Lock held, identity mismatch, unknown version or bad config.
    Refused(String),
    NonFinite(String),
    /// Two executions of one address produced different bytes (G1).
    Alarm(String),
    Missing(String),
    Corrupt(String),
    Other(String),
    /// ENOSPC, EIO and friends on a write: the step is aborted and retried.
    Io(String),
}

impl Error {
    pub fn code(&self) -> u8 {
        match self {
            Error::Refused(_) => 2,
            Error::NonFinite(_) => 3,
            Error::Alarm(_) => 4,
            Error::Missing(_) | Error::Corrupt(_) => 5,
            Error::Other(_) | Error::Io(_) => 1,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, msg) = match self {
            Error::Refused(m) => ("refused", m),
            Error::NonFinite(m) => ("non-finite halt", m),
            Error::Alarm(m) => ("DETERMINISM ALARM", m),
            Error::Missing(m) => ("store integrity: missing", m),
            Error::Corrupt(m) => ("store integrity: corrupt", m),
            Error::Other(m) => ("error", m),
            Error::Io(m) => ("i/o", m),
        };
        write!(f, "{kind}: {msg}")
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Other(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
