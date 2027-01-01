abbrev Span := Nat × Nat

def keep (cursor last : Nat) (cuts : List Span) : List Span :=
  match cuts with
  | [] => if cursor < last then [(cursor, last)] else []
  | (a,b) :: rest =>
    if a >= last then (if cursor < last then [(cursor, last)] else [])
    else (if a > cursor then [(cursor, a)] else []) ++ keep (max b cursor) last rest

def inside (f : Nat) (s : Span) : Prop := s.1 ≤ f ∧ f < s.2

theorem interval (f a b : Nat) :
    (∃ s ∈ (if a < b then [(a,b)] else []), inside f s) ↔ a ≤ f ∧ f < b := by
  split <;> simp [inside] <;> omega

theorem exact_frames (f cursor last : Nat) (cuts : List Span)
    (ordered : cuts.Pairwise (fun x y => x.1 ≤ y.1)) (valid : ∀ s ∈ cuts, s.1 ≤ s.2) :
    (∃ s ∈ keep cursor last cuts, inside f s) ↔
      cursor ≤ f ∧ f < last ∧ ∀ c ∈ cuts, ¬inside f c := by
  induction cuts generalizing cursor with
  | nil =>
    rw [keep, interval]
    simp
  | cons head rest ih =>
    obtain ⟨a,b⟩ := head
    simp only [List.pairwise_cons] at ordered
    simp only [List.forall_mem_cons] at valid
    have later : ∀ x ∈ rest, a ≤ x.1 := ordered.1
    have clear (h : f < a) : ∀ x ∈ rest, ¬inside f x := by
      intro x hx hit
      exact Nat.not_le_of_gt h (Nat.le_trans (later x hx) hit.1)
    rw [keep, List.forall_mem_cons]
    by_cases h : a ≥ last
    · rw [ite_eq_left h, interval]
      constructor
      · rintro ⟨lo, hi⟩
        exact ⟨lo, hi, fun hit => by have := hit.1; simp at this; omega, clear (by omega)⟩
      · exact fun p => ⟨p.1, p.2.1⟩
    · rw [ite_eq_right h]
      simp only [List.mem_append, or_and_right, exists_or]
      rw [interval, ih _ ordered.2 valid.2]
      change (_ ∨ _) ↔ cursor ≤ f ∧ f < last ∧ ¬(a ≤ f ∧ f < b) ∧ _
      by_cases early : f < a
      · constructor
        · rintro (p | p)
          · exact ⟨p.1, by omega, by omega, clear early⟩
          · exact ⟨by omega, p.2.1, by omega, p.2.2⟩
        · exact fun p => Or.inl ⟨p.1, early⟩
      · constructor
        · rintro (p | ⟨lo, hi, r⟩)
          · omega
          · exact ⟨by omega, hi, by omega, r⟩
        · rintro ⟨lo, hi, miss, r⟩
          exact Or.inr ⟨by omega, hi, r⟩

#print axioms exact_frames

example : keep 0 10 [(1,4), (3,5), (8,10)] = [(0,1), (5,8)] := by decide

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let nums := (line.trimAscii.toString.splitOn " ").map String.toNat!
    let mut cuts := []
    for i in [1:nums.length / 2] do
      cuts := (nums[2*i]!, nums[2*i+1]!) :: cuts
    IO.println (repr (keep nums[0]! nums[1]! cuts.reverse))
