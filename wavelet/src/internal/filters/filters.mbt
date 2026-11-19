///|
/// The reconstruction low-pass filter of dbN (db1 is Haar), a fresh copy,
/// or `None` outside 1 ..= 38.
pub fn daubechies(n : Int32) -> FixedArray[Double]? {
  row(db_table, n - 1)
}

///|
/// The reconstruction low-pass filter of symN, a fresh copy, or `None`
/// outside 2 ..= 20.
pub fn symlet(n : Int32) -> FixedArray[Double]? {
  row(sym_table, n - 2)
}

///|
/// The reconstruction low-pass filter of coifN, a fresh copy, or `None`
/// outside 1 ..= 17.
pub fn coiflet(n : Int32) -> FixedArray[Double]? {
  row(coif_table, n - 1)
}

///|
/// The reconstruction and decomposition low-pass filters of biorNr.Nd,
/// zero-padded to one length as PyWavelets stores them, fresh copies; `None`
/// for an order PyWavelets does not have.
pub fn biorthogonal(
  nr : Int32,
  nd : Int32,
) -> (FixedArray[Double], FixedArray[Double])? {
  for i, order in bior_orders {
    if order == (nr, nd) {
      return Some((bior_rec_table[i].copy(), bior_dec_table[i].copy()))
    }
  }
  None
}

///|
/// The reconstruction low-pass filter of dmey, a fresh copy.
pub fn discrete_meyer() -> FixedArray[Double] {
  dmey_table.copy()
}

///|
fn row(
  table : FixedArray[FixedArray[Double]],
  i : Int32,
) -> FixedArray[Double]? {
  if i >= 0 && i < table.length() {
    Some(table[i].copy())
  } else {
    None
  }
}
