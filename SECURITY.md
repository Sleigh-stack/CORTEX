# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Reporting a vulnerability

Open a private security advisory on GitHub
(`https://github.com/Sleigh-stack/CORTEX/security/advisories/new`) or email the
maintainer. Please do not open a public issue for memory-safety problems.

Include the platform, compiler, a minimal reproducing snippet and, if the issue is a
crash, the sanitizer output.

## Threat model

CORTEX is a local research tool:

- The engine executes C++ on data supplied by the Python process. Loading a `.cortex`
  file from an untrusted source is not a security boundary: the loader validates a SHA-256
  checksum and shape metadata, but the payload format is not designed to resist hostile
  input. Only load files you created.
- Studio binds to `127.0.0.1`, has no authentication, and is not intended for exposure to
  a network. Do not run it on a public interface.
- Datasets are downloaded from fixed HTTPS URLs (MNIST mirrors and the Tiny Shakespeare
  text file). No other network access is performed.
- No credentials, API keys or environment files are read or stored by the project.

## Known limitations

- No fuzzing has been performed on the tensor kernels; bounds are checked by
  `Tensor`'s view constructor, but integer overflow on enormous shapes is not defended
  against.
- The convolution backward pass allocates a temporary buffer per output channel; a very
  large kernel size can exhaust memory.
