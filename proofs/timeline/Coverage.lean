abbrev Window := Nat × Nat

def clear (start stop : Nat) (blocked : List Window) : Bool :=
  blocked.all fun (a,b) => decide (stop ≤ a ∨ b ≤ start)

theorem no_overlap (start stop : Nat) (blocked : List Window) (ok : clear start stop blocked = true)
    (f : Nat) (shown : start ≤ f ∧ f < stop) : ∀ w ∈ blocked, ¬(w.1 ≤ f ∧ f < w.2) := by
  simp only [clear, List.all_eq_true] at ok
  rintro ⟨a,b⟩ member
  have apart : stop ≤ a ∨ b ≤ start := of_decide_eq_true (ok (a,b) member)
  change ¬(a ≤ f ∧ f < b)
  omega

example : clear 5 10 [(0,5),(10,20)] = true := by decide

#print axioms no_overlap

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let nums := (line.trimAscii.toString.splitOn " ").map String.toNat!
    let mut blocked := []
    for i in [1:nums.length / 2] do
      blocked := (nums[2*i]!, nums[2*i+1]!) :: blocked
    IO.println (clear nums[0]! nums[1]! blocked.reverse)
