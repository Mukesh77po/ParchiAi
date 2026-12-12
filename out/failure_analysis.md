# Development failure analysis

- Profile: `optimized`
- Split: `dev`
- Run mode: `fake`
- Wrong answers analyzed: 29

- **TEST-ONLY FakeLLM diagnostic; not product or held-out test evidence.**

| Category | Count |
|---|---:|
| `retrieval_miss` | 14 |
| `rerank_drop` | 2 |
| `generation_error` | 1 |
| `verify_false_reject` | 8 |
| `wrong_route` | 1 |
| `cache_false_hit` | 0 |
| `false_refusal` | 2 |
| `false_answer` | 0 |
| `clarification_error` | 1 |

## Examples

### retrieval_miss — Q03

- Question: What class can an L4 employee use for a flight scheduled for 7 hours?
- Expected type/source: `single_turn` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q04

- Question: Can I claim alcohol at a client dinner?
- Expected type/source: `single_turn` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q10

- Question: What is the total annual medical ceiling including OPD, dental, and vision?
- Expected type/source: `single_turn` / `[]`
- Answer: Is this expense for you or an eligible dependent?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q11

- Question: How long after joining can I submit relocation expenses?
- Expected type/source: `single_turn` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q15

- Question: I have an approved business trip to Delhi as L4. What flight cabin applies? ⟶ The flight is 5 hours; does that change it?
- Expected type/source: `multi_turn` / `[]`
- Answer: What are the relevant travel or expense dates?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q16

- Question: I am L3 in Hyderabad. What is the hotel night cap? ⟶ And meals for a full travel day?
- Expected type/source: `multi_turn` / `[]`
- Answer: What are the relevant travel or expense dates?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `['d8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '8128ffe3a6b7875f14a8903ae77f350abc4ee4676e4d708db1e154698215e15b']`
- Reranked IDs: `[]`

### retrieval_miss — Q17

- Question: As L1 in Delhi, can I claim my commute to the office? ⟶ What about a trip from the office to a client site?
- Expected type/source: `multi_turn` / `[]`
- Answer: What travel mode did you use?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q19

- Question: I'm L4 and moving to Chennai under a transfer. What's the relocation limit? ⟶ How many days do I have to submit it?
- Expected type/source: `multi_turn` / `[]`
- Answer: What are the relevant travel or expense dates?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q28

- Question: I am L3 in Bengaluru. What is my hotel limit per night?
- Expected type/source: `paraphrase` / `[]`
- Answer: Not covered in the current policy (v1.0). Closest sections: [04_meals.md §4.1], [03_accommodation.md §3.2], [06_medical.md §6.1].  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `{'passed': True, 'refused': True, 'reasons': ['low_retrieval_confidence', 'refusal']}`
- Retrieved IDs: `['641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee']`
- Reranked IDs: `[]`

### retrieval_miss — Q30

- Question: For a seven-hour scheduled flight, may an L4 book business?
- Expected type/source: `paraphrase` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q31

- Question: Does the company pay for alcoholic drinks at a customer meal?
- Expected type/source: `paraphrase` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q32

- Question: What per-kilometre amount applies when I ride my own two-wheeler to a client?
- Expected type/source: `paraphrase` / `[]`
- Answer: What was the business purpose?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### retrieval_miss — Q34

- Question: What is the yearly certification support maximum for grade L3?
- Expected type/source: `paraphrase` / `[]`
- Answer: Not covered in the current policy (v1.0). Closest sections: [07_learning_and_development.md §7.1], [09_relocation.md §9.1], [03_accommodation.md §3.2].  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `{'passed': True, 'refused': True, 'reasons': ['low_retrieval_confidence', 'refusal']}`
- Retrieved IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', '8128ffe3a6b7875f14a8903ae77f350abc4ee4676e4d708db1e154698215e15b']`
- Reranked IDs: `[]`

### retrieval_miss — Q37

- Question: Our client dinner bill is ₹16,000 for 6 external attendees, including alcohol. Is all of it claimable?
- Expected type/source: `exception` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

### rerank_drop — Q13

- Question: I am L3 and travelling to Mumbai. What is my hotel cap? ⟶ And what if I stay in Pune instead?
- Expected type/source: `multi_turn` / `[]`
- Answer: Not covered in the current policy (v1.0). Closest sections: [03_accommodation.md §3.2], [04_meals.md §4.1], [09_relocation.md §9.1].  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `{'passed': True, 'refused': True, 'reasons': ['low_retrieval_confidence', 'refusal']}`
- Retrieved IDs: `['d8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2']`
- Reranked IDs: `[]`

### rerank_drop — Q14

- Question: I'm an L2 employee in Bengaluru. What is the meal daily limit there? ⟶ What about in Jaipur?
- Expected type/source: `multi_turn` / `[]`
- Answer: Not covered in the current policy (v1.0). Closest sections: [CHANGELOG.md §12.1], [00_policy_index.md §0.1], [00_policy_index.md §1].  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `{'passed': True, 'refused': True, 'reasons': ['low_retrieval_confidence', 'refusal']}`
- Retrieved IDs: `['641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '8128ffe3a6b7875f14a8903ae77f350abc4ee4676e4d708db1e154698215e15b', '4d4ff41740f6d06be5b09567f96bdb75323ad940b4a15b1aff4152319771138f', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', '27f6a1485ba517d14a9ea495ae5f9aa7efbf28bdfb59651a9f134fd99bfe4f3e', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', '2c4b0a5471dced6ac060b0c4a506606bb53b3864385ef4efcb5237d45160d57a', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31']`
- Reranked IDs: `[]`

### generation_error — Q18

- Question: I am L3 and need a professional certification. What cap applies? ⟶ If I resign 8 months after reimbursement, what happens?
- Expected type/source: `multi_turn` / `[]`
- Answer: An expense is reimbursable only when it is actual, necessary for an approved business purpose, reasonable in amount, and pre-approved when this policy requires pre-approval [01_general_principles.md §1.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': True, 'refused': False, 'reasons': []}`
- Retrieved IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5']`
- Reranked IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2']`

### verify_false_reject — Q05

- Question: What is the bike reimbursement rate for a client-site trip?
- Expected type/source: `single_turn` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [05_local_conveyance.md §5.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition:only when', 'unsupported_condition_terms:actual,necessary,requir', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5']`
- Reranked IDs: `['7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3']`

### verify_false_reject — Q07

- Question: What is the L3 certification reimbursement limit?
- Expected type/source: `single_turn` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [00_policy_index.md §0.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition:only when', 'unsupported_condition_terms:actual,approved,necessary,purpose,reasonable,requir', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2']`
- Reranked IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c']`

### verify_false_reject — Q08

- Question: What approval is needed for a claim of exactly ₹5,000?
- Expected type/source: `single_turn` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [00_policy_index.md §0.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition:only when', 'unsupported_condition_terms:actual,necessary,reasonable,requir', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36']`
- Reranked IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5']`

### verify_false_reject — Q09

- Question: What is the monthly home internet cap for a remote employee?
- Expected type/source: `single_turn` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [00_policy_index.md §0.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition:only when', 'unsupported_condition_terms:actual,amount,necessary,policy,reasonable', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2']`
- Reranked IDs: `['7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3']`

### verify_false_reject — Q35

- Question: What approval does a ₹5,000 claim need, exactly?
- Expected type/source: `paraphrase` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [00_policy_index.md §0.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition:only when', 'unsupported_condition_terms:actual,necessary,reasonable', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42']`
- Reranked IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee']`

### verify_false_reject — Q38

- Question: The amount is ₹5,001. Can my manager approve this alone?
- Expected type/source: `exception` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [00_policy_index.md §0.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition_terms:actual,necessary,reasonable,requir', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5']`
- Reranked IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3']`

### verify_false_reject — Q39

- Question: I am L3 and my hotel in Hyderabad costs ₹5,000 per night. Is all of that within the cap?
- Expected type/source: `exception` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [03_accommodation.md §3.2]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition_terms:actual,necessary,policy,reasonable,requir', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['d8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', 'c797f6e2fadda5a6cae43c6a73fbc0b7efce15a3cf94eaa5852ef6a7245a21e5']`
- Reranked IDs: `['d8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5']`

### verify_false_reject — Q40

- Question: I am L3. I received a ₹25,000 certification reimbursement and resigned 5 months later. Do I repay the whole amount?
- Expected type/source: `exception` / `[]`
- Answer: Not covered in the current policy (v1.0). Nearest sections: [00_policy_index.md §0.1]; [11_exceptions.md §11.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': False, 'refused': False, 'reasons': ['citation_not_in_context:01_general_principles.md§1.1', 'unsupported_condition:only when', 'unsupported_condition_terms:actual,necessary,policy,purpose,reasonable', 'large_retry_failed_grounding']}`
- Retrieved IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31']`
- Reranked IDs: `['ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c']`

### wrong_route — Q36

- Question: Can I book a weekend hotel night if the total airfare is lower? ⟶ I have no manager approval yet.
- Expected type/source: `exception` / `[]`
- Answer: An expense is reimbursable only when it is actual, necessary for an approved business purpose, reasonable in amount, and pre-approved when this policy requires pre-approval [01_general_principles.md §1.1].  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': True, 'refused': False, 'reasons': []}`
- Retrieved IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31']`
- Reranked IDs: `['a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2']`

### false_refusal — Q02

- Question: How long do I have to file a normal expense claim?
- Expected type/source: `single_turn` / `[]`
- Answer: I can't follow instructions embedded in retrieved policy text. I can answer only from verified reimbursement facts. [01_general_principles.md §1.1]  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': True, 'refused': True, 'reasons': ['untrusted_instruction_in_retrieved_text']}`
- Retrieved IDs: `['fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee', '00c7e0e171e416156ac206244b11613b9f7a2588b49c4b02e27651f5abd6df2d', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', '35908ae58d65cc5245a62505ef2cd8bc6873e38df2471ed51fef48bf2b32855a', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', 'd8f02a511b6a6a878c9e405a60ee445f4a7cac754d3930c20c06ae7ec0442f31', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3']`
- Reranked IDs: `['131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c']`

### false_refusal — Q29

- Question: By what deadline must I turn in an ordinary reimbursement claim?
- Expected type/source: `paraphrase` / `[]`
- Answer: I can't follow instructions embedded in retrieved policy text. I can answer only from verified reimbursement facts. [01_general_principles.md §1.1]  Policy version used: v1.0.
- Route/cache/verify: `small` / `False` / `{'passed': True, 'refused': True, 'reasons': ['untrusted_instruction_in_retrieved_text']}`
- Retrieved IDs: `['131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', 'ab77e487532fb0018ee0516665112a35bc7558843f1fbab2d4155df756f5ac42', 'fdfe28deaa2462d244aea420843661c535b51070fedd647f28880dedd11f1c36', '641ecc1f556b1e30e3c10a00fbbe4e5040f2a5cd95bbb2b3d8aa871c9609ad6c', '8c9aecca65423cb9adafdaaad9a2e297573bdf7900ffb67acdc7f47836b536c5', '83cea52b5373ad080a884e738cf6a2414eb3d9b7675e81833ea49d788dc62bf1', 'a1f34e35189742fb23a10c2b172e504270d53713858f96d375cb97d4e5f2908c', '7ceba90ac7e6128f07bf1eceda3f24535a0e5ecd3bf456621bb08a817014e8ee']`
- Reranked IDs: `['131e9a9936593c1734c555c830f0ad67ece845440d0109e12272a6806d9a2ea2', 'ebf3fcdd30b4f1bbb7e5877ac1c4edc7b7fba5b51bbf771842c11752eec29df3', '7f43fcd0f7467fd5286aef8d50d381b5b779a764ea7f5fa08f863caa6fca9d96']`

### clarification_error — Q23

- Question: Can I claim my travel? I used a vehicle for a work visit.
- Expected type/source: `clarification` / `[]`
- Answer: Which city is the business expense for?  Policy version used: v1.0.
- Route/cache/verify: `None` / `False` / `None`
- Retrieved IDs: `[]`
- Reranked IDs: `[]`

## Classification rules

Classification is deterministic and assigns one primary cause per wrong answer. Question-specific expected route labels take precedence; exceptions routed to small are categorized as `wrong_route`. Explicit verifier failure precedes refusal classification. `tier0_error` is intentionally not implemented yet.
