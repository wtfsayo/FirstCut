-- 0 = unsupported, 1 = CC0, 2–4 = CC BY, 5 = CC BY-SA 4.0.
def allowed (family : Nat) (matchingUrl shareAlike : Bool) : Bool :=
  decide (1 ≤ family ∧ family ≤ 5) && (family != 5 || shareAlike) && matchingUrl

theorem only_supported (family : Nat) (matchingUrl shareAlike : Bool)
    (ok : allowed family matchingUrl shareAlike = true) :
    1 ≤ family ∧ family ≤ 5 ∧ matchingUrl = true ∧ (family = 5 → shareAlike = true) := by
  simp only [allowed, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, bne_iff_ne] at ok
  exact ⟨ok.1.1.1, ok.1.1.2, ok.2, fun h => ok.1.2.resolve_left (not_not_intro h)⟩

example : allowed 5 true true = true := by decide
#print axioms only_supported

def publisherAllowed (film verified image cc0 : Bool) : Bool :=
  if film then verified else image && cc0

theorem needs_item_rights (film verified image cc0 : Bool)
    (ok : publisherAllowed film verified image cc0 = true) :
    (film = true → verified = true) ∧ (film = false → image = true ∧ cc0 = true) := by
  cases film <;> simp_all [publisherAllowed]

example : publisherAllowed true true false false = true := by decide
example : publisherAllowed false false true true = true := by decide
#print axioms needs_item_rights

def main : IO Unit := do
  for family in [0:7] do
    for matchingUrl in [false, true] do
      for shareAlike in [false, true] do
        IO.println (allowed family matchingUrl shareAlike)
  for film in [false, true] do
    for verified in [false, true] do
      for image in [false, true] do
        for cc0 in [false, true] do
          IO.println (publisherAllowed film verified image cc0)
