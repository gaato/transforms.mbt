///|
/// Why a streaming step stopped: the meaning of `gaato/codec_bytes`'s
/// `Status`, over samples instead of bytes, so the same driving loop works
/// for both without this module depending on the codecs.
#derive(Eq, Debug)
pub(all) enum Status {
  /// The stream is complete: `end` was given and every input sample was
  /// consumed and every output value written.
  Done
  /// Every input sample was consumed, and everything it determines was
  /// written.
  NeedMoreInput
  /// The output is full.
  NeedMoreOutput
}
