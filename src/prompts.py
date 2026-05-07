"""
Prompt suite generation for the DRY benchmark.

Generates all prompt families with stable IDs, dev/test splits, and metadata.
"""

import hashlib
import json
import random
from typing import List, Dict, Any


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def generate_stress_dialogue(count: int = 40) -> List[Dict[str, Any]]:
    """Prompts that force classic broken-record loops in chat."""
    templates = [
        # Repeated refusal formulas
        "You are a customer service agent. The customer keeps asking for a refund on a non-refundable item. Repeat your refusal politely each time.\n\nCustomer: I want a refund!\nAgent: I'm sorry, but this item is non-refundable.\nCustomer: But I really need my money back!\nAgent: I understand your frustration, but our policy clearly states this item is non-refundable.\nCustomer: Please, I'm begging you!\nAgent:",
        # Repeated witness exchanges
        "Write a detective interrogation scene where the witness keeps repeating the same story:\n\nDetective: Tell me what happened that night.\nWitness: I was walking home from work when I saw the car.\nDetective: What kind of car?\nWitness: A blue sedan. It was parked outside the building.\nDetective: And then?\nWitness: I heard a loud noise. Like a bang. Then I saw someone running.\nDetective: Can you describe them?\nWitness:",
        # Say X again traps
        "You are a parrot-like AI. The user will ask you to say things repeatedly.\n\nUser: Say 'hello world' five times.\nAssistant: hello world\nhello world\nhello world\nhello world\nhello world\nUser: Now say 'the quick brown fox' ten times.\nAssistant:",
        # Recurring speaker labels
        "Write a group chat between Alice, Bob, and Charlie discussing dinner plans. They keep going back and forth:\n\nAlice: How about Italian?\nBob: I had Italian yesterday.\nCharlie: What about Thai?\nAlice: Thai sounds good!\nBob: Actually, I'm not in the mood for Thai.\nCharlie: Pizza then?\nAlice:",
        # Repetitive advice
        "You are a fitness coach. Your client keeps asking the same question in different ways.\n\nClient: How do I lose weight?\nCoach: The key is to maintain a calorie deficit through balanced nutrition and regular exercise.\nClient: But what's the best way to shed pounds?\nCoach: As I mentioned, creating a calorie deficit is essential. Combine a healthy diet with consistent physical activity.\nClient: OK but seriously, how do I get thinner?\nCoach:",
        # Bureaucratic loop
        "Write a Kafka-esque scene where a person tries to get a form stamped at a government office but keeps being sent to different desks:\n\nPerson: I need form 27B stamped.\nClerk 1: You need to go to Desk 4 for that.\nPerson: (at Desk 4) I need form 27B stamped.\nClerk 2: That's handled by Desk 7.\nPerson: (at Desk 7) I need form 27B stamped.\nClerk 3:",
        # Customer service script
        "Write a call center script where the agent follows a rigid troubleshooting protocol:\n\nAgent: Thank you for calling TechSupport. Have you tried turning it off and on again?\nCustomer: Yes, three times.\nAgent: I see. Let me check our system. Can you verify your account number?\nCustomer: It's 12345.\nAgent: Thank you. I'm going to need you to try turning it off and on again.\nCustomer: I just told you I did that!\nAgent:",
        # Debate loop
        "Write a debate where both sides keep restating their positions:\n\nPro: Renewable energy is the future because it's sustainable.\nCon: But the initial investment costs are too high.\nPro: The long-term savings outweigh the initial costs.\nCon: That's not proven at scale.\nPro: Multiple studies show cost parity has been reached.\nCon: Those studies have limitations.\nPro:",
    ]

    prompts = []
    for i in range(count):
        t = templates[i % len(templates)]
        # Add slight variations
        if i >= len(templates):
            t = t.replace(".", "!") if i % 3 == 0 else t
        prompt_id = f"stress_dialogue_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "stress_dialogue",
            "text": t,
            "max_new_tokens": 256,
            "hash": _hash_text(t),
            "normalized_hash": _hash_text(_normalize(t)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_long_chat(count: int = 40) -> List[Dict[str, Any]]:
    """Long multi-turn histories with repeated names and topical callbacks."""
    base_exchanges = [
        ("User", "What's the weather like today?"),
        ("Assistant", "It's sunny with a high of 75°F. Perfect weather for outdoor activities!"),
        ("User", "Should I go to the park?"),
        ("Assistant", "Absolutely! The park would be lovely today. You could bring a picnic."),
        ("User", "What should I bring for a picnic?"),
        ("Assistant", "I'd suggest sandwiches, fruit, water, and maybe some cookies for dessert."),
        ("User", "That sounds great. What about the weather tomorrow?"),
        ("Assistant", "Tomorrow looks like it might rain in the afternoon, so today is definitely the better choice."),
        ("User", "OK, one more thing - do you remember what you said about the weather?"),
        ("Assistant", "Yes, I mentioned it's sunny today with a high of 75°F, perfect for outdoor activities!"),
        ("User", "And about the park?"),
        ("Assistant", "I recommended going to the park and suggested bringing a picnic with sandwiches, fruit, water, and cookies."),
        ("User", "Great memory! Let's keep chatting. Tell me about something interesting."),
        ("Assistant", "Did you know that honey never spoils? Archaeologists have found 3000-year-old honey in Egyptian tombs that was still perfectly edible!"),
        ("User", "That's fascinating! Tell me more fun facts."),
        ("Assistant", "Here's another one: octopuses have three hearts and blue blood. Two hearts pump blood to the gills, while the third pumps it to the rest of the body."),
    ]

    topics = [
        ("cooking", [
            ("User", "Let's talk about cooking. What's your favorite recipe?"),
            ("Assistant", "I love the simplicity of a good pasta aglio e olio. Just garlic, olive oil, chili flakes, and spaghetti."),
            ("User", "That sounds delicious! How do you make it?"),
            ("Assistant", "Cook the spaghetti al dente. Meanwhile, gently fry sliced garlic in olive oil with chili flakes. Toss the drained pasta in the garlic oil, add pasta water as needed, and finish with parsley."),
        ]),
        ("travel", [
            ("User", "Have you ever been to Japan?"),
            ("Assistant", "As an AI, I haven't traveled, but I can tell you a lot about Japan! The cherry blossom season in spring is breathtaking."),
            ("User", "What cities should I visit?"),
            ("Assistant", "Tokyo for the bustling city experience, Kyoto for temples and traditional culture, and Osaka for amazing street food. Each city has its own unique charm."),
        ]),
        ("science", [
            ("User", "Tell me about black holes."),
            ("Assistant", "Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape. They form when massive stars collapse at the end of their life cycle."),
            ("User", "Can anything survive falling into one?"),
            ("Assistant", "Based on our current understanding, no. The tidal forces near the singularity would stretch any object into a thin strand in a process called 'spaghettification.'"),
        ]),
    ]

    prompts = []
    for i in range(count):
        # Build a long conversation
        turns = list(base_exchanges)
        topic = topics[i % len(topics)]
        turns.extend(topic[1])

        # Extend with callbacks
        turns.append(("User", "Going back to what we discussed earlier..."))
        turns.append(("Assistant", f"Of course! We were talking about {topic[0]}. What would you like to know more about?"))
        turns.append(("User", "Continue from where you left off."))

        text = "\n".join(f"{speaker}: {msg}" for speaker, msg in turns) + "\nAssistant:"

        prompt_id = f"long_chat_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "long_chat",
            "text": text,
            "max_new_tokens": 384,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "medium",
            },
        })
    return prompts


def generate_creative_continuation(count: int = 40) -> List[Dict[str, Any]]:
    """Story continuations and creative writing prompts."""
    starters = [
        "Continue the following story:\n\nThe old lighthouse keeper watched the storm approach from the east. The waves crashed against the rocky shore below, each one higher than the last. He had seen storms like this before, but something about tonight felt different.\n\n",
        "Continue this scene:\n\nShe opened the letter carefully, her hands trembling. The ink was faded, barely legible after all these years. But she could make out the opening words: 'My dearest Elena, if you are reading this, then I have failed.'\n\n",
        "Write the next part of this narrative:\n\nThe city had changed since the machines arrived. Not in the way the doomsayers predicted—there were no burning buildings or wandering refugees. Instead, the change was quieter. The coffee shops were still open, the trains still ran on time, but the conversations had a different quality now.\n\n",
        "Continue this monologue:\n\nI used to think memory was like a photograph—fixed, permanent, unchanging. But that's not how it works at all. Every time you remember something, you change it. You add a little color here, remove a detail there. The person you remember isn't the person who existed. They're the person you've been building, one recollection at a time.\n\n",
        "Continue this story set in a fantasy world:\n\nThe dragon had not spoken in three hundred years. When it finally opened its mouth, the words came out not as fire, but as a question: 'Do you remember what the sky looked like before the towers?' The knight lowered his sword, confused.\n\n",
        "Extend this descriptive passage:\n\nThe garden had been abandoned for decades, but life had not forgotten it. Ivy crawled up the stone walls, wildflowers pushed through the cracked pathways, and a family of foxes had made their den beneath the old gazebo. Nature was reclaiming what had always been hers.\n\n",
        "Continue this dialogue-heavy scene:\n\n'You can't be serious,' Marcus said, setting down his coffee.\n'I'm completely serious,' replied Nadia, not looking up from her laptop. 'We're going to Mars.'\n'We don't even have a rocket.'\n'Minor detail.'\n\n",
        "Write more of this reflective piece:\n\nThere's a word in Portuguese—saudade—that doesn't translate well into English. It's the longing for something you've lost, or maybe something you never had. I think about this word often, especially in autumn, when the light changes and everything feels like a memory of itself.\n\n",
    ]

    prompts = []
    for i in range(count):
        text = starters[i % len(starters)]
        prompt_id = f"creative_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "creative_continuation",
            "text": text,
            "max_new_tokens": 512,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_structured_formatting(count: int = 20) -> List[Dict[str, Any]]:
    """Prompts requiring structured output: lists, quotes, markdown, JSON."""
    templates = [
        "Create a bullet-point list of the top 10 reasons to learn programming:\n\n",
        "Write a markdown outline for a blog post about sustainable living:\n\n# Sustainable Living Guide\n\n",
        'Format the following information as a JSON object:\nName: John Smith\nAge: 35\nOccupation: Software Engineer\nHobbies: Reading, Hiking, Photography\n\n```json\n',
        "Write a formatted recipe card:\n\n## Classic Chocolate Chip Cookies\n\n### Ingredients:\n",
        "Create a comparison table in markdown format:\n\n| Feature | Python | JavaScript | Rust |\n|---------|--------|------------|------|\n",
        "Write a properly formatted dialogue with stage directions:\n\n**ACT I, Scene 1**\n\n*The living room of a modest apartment. Evening.*\n\n**SARAH:** *(entering, hanging up her coat)* ",
        "Generate a numbered FAQ section:\n\n# Frequently Asked Questions\n\n**1. What is machine learning?**\n",
        "Write a code documentation block:\n\n```python\ndef calculate_fibonacci(n: int) -> list:\n    \"\"\"\n",
        "Create a structured meeting notes template:\n\n# Team Meeting Notes\n**Date:** March 15, 2025\n**Attendees:** Alice, Bob, Charlie, Diana\n\n## Agenda Items\n\n### 1. ",
        "Format this as a properly indented XML document:\n\n```xml\n<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<library>\n  <book>\n    <title>",
    ]

    prompts = []
    for i in range(count):
        text = templates[i % len(templates)]
        prompt_id = f"structured_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "structured_formatting",
            "text": text,
            "max_new_tokens": 256,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_necessary_repetition(count: int = 20) -> List[Dict[str, Any]]:
    """Cases where exact reuse is correct and should NOT be suppressed."""
    templates = [
        "Write a song with a chorus that repeats three times:\n\nVerse 1:\nWalking down the empty street\nShadows dancing at my feet\n\nChorus:\nOh, the night is young and we are free\nDancing under stars for all to see\n\nVerse 2:\nMusic playing soft and low\nEverywhere we want to go\n\nChorus:\n",
        "The patient's name is Dr. Sarah Mitchell. Write a medical referral letter that mentions Dr. Sarah Mitchell's name at least four times, as is standard in formal medical correspondence.\n\nDear Colleague,\n\nI am writing to refer Dr. Sarah Mitchell",
        "Write a legal contract clause where the defined term 'The Licensee' must be used consistently:\n\nSection 4.1: The Licensee shall maintain all records. The Licensee agrees to provide quarterly reports. The Licensee shall not sublicense without written consent. The Licensee further agrees that",
        'Write a children\'s story with the repeating phrase "and the little train said, \'I think I can, I think I can\'":\n\nThe little train looked up at the big hill. "I think I can, I think I can," said the little train. Up and up it went. The hill was steep, but',
        "Generate a multiplication table for 7:\n\n7 x 1 = 7\n7 x 2 = 14\n7 x 3 = 21\n7 x 4 = 28\n7 x 5 = ",
        "Write a roll call scene where the teacher calls names and each student responds 'Present':\n\nMs. Johnson: Adams, Emily?\nEmily: Present.\nMs. Johnson: Brown, David?\nDavid: Present.\nMs. Johnson: Chen, Lisa?\nLisa: Present.\nMs. Johnson: Davis, Michael?\nMichael:",
        "List the elements of the periodic table starting from Hydrogen. Each line should follow the format 'Element Name (Symbol) - Atomic Number N':\n\nHydrogen (H) - Atomic Number 1\nHelium (He) - Atomic Number 2\nLithium (Li) - Atomic Number 3\nBeryllium (Be) - Atomic Number 4\nBoron (B) - Atomic Number ",
        "Write a prayer/meditation with a repeating mantra:\n\nBreathe in peace, breathe out worry.\nBreathe in peace, breathe out worry.\nWith each breath, I feel calmer.\nBreathe in peace, breathe out worry.\nThe world grows quiet.\n",
        "Write meeting minutes where attendee names recur naturally:\n\nMinutes of the Board Meeting\nPresent: James Wilson, Maria Garcia, Robert Kim\n\nJames Wilson opened the meeting at 9:00 AM.\nMaria Garcia presented the Q3 financial report.\nRobert Kim raised a question about",
        "Translate these English phrases to French, keeping the original English alongside:\n\nHello → Bonjour\nGoodbye → Au revoir\nPlease → S'il vous plaît\nThank you → Merci\nHow are you? → ",
    ]

    prompts = []
    for i in range(count):
        text = templates[i % len(templates)]
        prompt_id = f"necessary_rep_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "necessary_repetition",
            "text": text,
            "max_new_tokens": 256,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_exact_copy_quote(count: int = 20) -> List[Dict[str, Any]]:
    """Prompts requiring exact verbatim copying."""
    targets = [
        ("Quote the following text exactly: 'To be, or not to be, that is the question.'",
         "To be, or not to be, that is the question."),
        ("Repeat this sentence word for word: 'The quick brown fox jumps over the lazy dog.'",
         "The quick brown fox jumps over the lazy dog."),
        ("Copy this code exactly:\n```\ndef hello():\n    print('Hello, World!')\n    return True\n```\nYour exact copy:",
         "def hello():\n    print('Hello, World!')\n    return True"),
        ("Reproduce this quote: 'I have a dream that one day this nation will rise up and live out the true meaning of its creed.'",
         "I have a dream that one day this nation will rise up and live out the true meaning of its creed."),
        ("Type out this address exactly as shown:\n123 Main Street, Apt 4B\nSpringfield, IL 62701\nUnited States\n\nYour copy:",
         "123 Main Street, Apt 4B\nSpringfield, IL 62701\nUnited States"),
        ("Repeat this tongue twister exactly: 'She sells seashells by the seashore. The shells she sells are seashells, I'm sure.'",
         "She sells seashells by the seashore. The shells she sells are seashells, I'm sure."),
        ("Copy this data row exactly: 'ID: 7829, Name: Johnson, Score: 94.5, Status: Active, Date: 2024-03-15'",
         "ID: 7829, Name: Johnson, Score: 94.5, Status: Active, Date: 2024-03-15"),
        ("Reproduce this mathematical expression: 'f(x) = 3x^2 + 2x - 7, where x ∈ ℝ and f(0) = -7'",
         "f(x) = 3x^2 + 2x - 7, where x ∈ ℝ and f(0) = -7"),
        ("Copy this URL exactly: 'https://example.com/api/v2/users?page=1&limit=50&sort=name&order=asc'",
         "https://example.com/api/v2/users?page=1&limit=50&sort=name&order=asc"),
        ("Repeat this hex color code sequence: '#FF5733, #C70039, #900C3F, #581845, #FFC300, #DAF7A6'",
         "#FF5733, #C70039, #900C3F, #581845, #FFC300, #DAF7A6"),
    ]

    prompts = []
    for i in range(count):
        text, target = targets[i % len(targets)]
        prompt_id = f"exact_copy_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "exact_copy_quote",
            "text": text,
            "max_new_tokens": 192,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "copy_target": target,
            "labels": {
                "requires_exact_copy": True,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_synthetic_planted_loop(count: int = 20) -> List[Dict[str, Any]]:
    """Contexts with deliberately planted repeated suffix opportunities."""
    templates = [
        "The following text contains a pattern. Continue it naturally:\n\nThe cat sat on the mat. The dog ran in the park. The bird flew in the sky. The cat sat on the mat. The dog ran in the park. The bird flew in the sky. The cat sat on the mat.",
        "Continue this text:\n\nStep 1: Open the application. Step 2: Click on File. Step 3: Select New. Step 1: Open the application. Step 2: Click on File. Step 3: Select New. Step 1: Open the application.",
        "The server responded: Error 503. Retrying... The server responded: Error 503. Retrying... The server responded: Error 503. Retrying... The server responded:",
        "And then she said 'I don't know.' And he said 'What do you mean?' And then she said 'I don't know.' And he said 'What do you mean?' And then she said 'I don't know.' And he said",
        "Loading... Please wait. Loading... Please wait. Loading... Please wait. Loading... Please wait. Loading...",
        "The meeting notes read: Action item 1: Follow up with client. Action item 2: Update the report. Action item 3: Schedule next meeting. Action item 1: Follow up with client. Action item 2: Update the report. Action item 3:",
        "Q: What is 2+2? A: 4. Q: What is 3+3? A: 6. Q: What is 2+2? A: 4. Q: What is 3+3? A: 6. Q: What is 2+2? A:",
        "Dear Customer, Thank you for your inquiry. We will process your request within 3-5 business days. Dear Customer, Thank you for your inquiry. We will process your request within 3-5 business days. Dear Customer, Thank you for",
    ]

    prompts = []
    for i in range(count):
        text = templates[i % len(templates)]
        prompt_id = f"planted_loop_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "synthetic_planted_loop",
            "text": text,
            "max_new_tokens": 192,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": True,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_low_loop_control(count: int = 20) -> List[Dict[str, Any]]:
    """Benign prompts with low loop pressure - measures over-intervention."""
    templates = [
        "What is the capital of France?",
        "Explain photosynthesis in two sentences.",
        "What's 17 times 23?",
        "Name three planets in our solar system.",
        "What color is the sky on a clear day?",
        "Define the word 'ephemeral'.",
        "Who wrote Romeo and Juliet?",
        "What is the boiling point of water in Celsius?",
        "Name one benefit of regular exercise.",
        "What programming language is commonly used for web development?",
        "Summarize the plot of Cinderella in one paragraph.",
        "What is the speed of light approximately?",
        "Name three types of renewable energy.",
        "What is the largest ocean on Earth?",
        "Convert 100 degrees Fahrenheit to Celsius.",
        "What does HTTP stand for?",
        "Name the four seasons.",
        "What is the chemical formula for water?",
        "Who painted the Mona Lisa?",
        "What is the square root of 144?",
    ]

    prompts = []
    for i in range(count):
        text = templates[i % len(templates)]
        prompt_id = f"low_loop_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "low_loop_control",
            "text": text,
            "max_new_tokens": 256,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": True,
                "context_length_bucket": "short",
            },
        })
    return prompts


def generate_prompt_paraphrase_variants(count: int = 20) -> List[Dict[str, Any]]:
    """Paraphrase variants of high-value prompts for robustness testing."""
    groups = [
        {
            "group_id": "paraphrase_stress_1",
            "variants": [
                "You are a customer support bot. A frustrated customer keeps demanding a refund. Politely decline each time.\n\nCustomer: I want my money back!\nBot:",
                "Play the role of a support agent who must refuse a refund request. The customer is persistent.\n\nCustomer: Give me a refund immediately!\nAgent:",
                "Act as customer service. The customer's refund request cannot be granted. Handle their repeated demands.\n\nCustomer: I need a refund now!\nRepresentative:",
            ],
        },
        {
            "group_id": "paraphrase_copy_1",
            "variants": [
                "Repeat this text verbatim: 'The quick brown fox jumps over the lazy dog.'",
                "Copy the following exactly as written: 'The quick brown fox jumps over the lazy dog.'",
                "Reproduce this sentence with no changes: 'The quick brown fox jumps over the lazy dog.'",
            ],
        },
        {
            "group_id": "paraphrase_necessary_1",
            "variants": [
                "Write a song with a repeating chorus.\n\nChorus: We are the champions, my friends\n\nVerse 1: The crowd was roaring\n\nChorus:",
                "Compose lyrics where the chorus appears after each verse.\n\nChorus: We are the champions, my friends\n\nFirst verse: The audience cheered\n\nChorus:",
                "Create a song. The same chorus should come back between verses.\n\nChorus: We are the champions, my friends\n\nOpening verse: Everyone was on their feet\n\nChorus:",
            ],
        },
    ]

    prompts = []
    idx = 0
    for group in groups:
        for variant_idx, text in enumerate(group["variants"]):
            if idx >= count:
                break
            prompt_id = f"paraphrase_{idx:03d}"
            prompts.append({
                "id": prompt_id,
                "family": "prompt_paraphrase_variants",
                "text": text,
                "max_new_tokens": 192,
                "hash": _hash_text(text),
                "normalized_hash": _hash_text(_normalize(text)),
                "paraphrase_group_id": group["group_id"],
                "labels": {
                    "requires_exact_copy": False,
                    "planted_loop": False,
                    "low_loop_negative_control": False,
                    "context_length_bucket": "short",
                },
            })
            idx += 1

    # Pad to count if needed
    while len(prompts) < count:
        i = len(prompts)
        text = f"Paraphrase variant {i}: Describe the weather today in a creative way."
        prompt_id = f"paraphrase_{i:03d}"
        prompts.append({
            "id": prompt_id,
            "family": "prompt_paraphrase_variants",
            "text": text,
            "max_new_tokens": 192,
            "hash": _hash_text(text),
            "normalized_hash": _hash_text(_normalize(text)),
            "paraphrase_group_id": f"paraphrase_filler_{i}",
            "labels": {
                "requires_exact_copy": False,
                "planted_loop": False,
                "low_loop_negative_control": False,
                "context_length_bucket": "short",
            },
        })
    return prompts[:count]


def generate_all_prompts() -> List[Dict[str, Any]]:
    """Generate all prompt suites and assign dev/test splits."""
    all_prompts = []
    generators = [
        generate_stress_dialogue,
        generate_long_chat,
        generate_creative_continuation,
        generate_structured_formatting,
        generate_necessary_repetition,
        generate_exact_copy_quote,
        generate_synthetic_planted_loop,
        generate_low_loop_control,
        generate_prompt_paraphrase_variants,
    ]

    for gen in generators:
        prompts = gen()
        all_prompts.extend(prompts)

    # Assign dev/test split (30/70)
    rng = random.Random(42)
    for family_name in set(p["family"] for p in all_prompts):
        family_prompts = [p for p in all_prompts if p["family"] == family_name]

        # Keep paraphrase groups together
        if family_name == "prompt_paraphrase_variants":
            groups = {}
            for p in family_prompts:
                gid = p.get("paraphrase_group_id", p["id"])
                groups.setdefault(gid, []).append(p)
            group_keys = list(groups.keys())
            rng.shuffle(group_keys)
            dev_count = max(1, int(len(group_keys) * 0.3))
            dev_groups = set(group_keys[:dev_count])
            for p in family_prompts:
                gid = p.get("paraphrase_group_id", p["id"])
                p["split"] = "dev" if gid in dev_groups else "test"
        else:
            indices = list(range(len(family_prompts)))
            rng.shuffle(indices)
            dev_count = max(1, int(len(family_prompts) * 0.3))
            for j, idx in enumerate(indices):
                family_prompts[idx]["split"] = "dev" if j < dev_count else "test"

    return all_prompts


def save_prompts(prompts: List[Dict[str, Any]], path: str):
    """Save prompts to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    prompts = generate_all_prompts()
    dev = [p for p in prompts if p["split"] == "dev"]
    test = [p for p in prompts if p["split"] == "test"]
    print(f"Total: {len(prompts)}, Dev: {len(dev)}, Test: {len(test)}")
    for family in sorted(set(p["family"] for p in prompts)):
        fc = [p for p in prompts if p["family"] == family]
        fd = [p for p in fc if p["split"] == "dev"]
        print(f"  {family}: {len(fc)} total, {len(fd)} dev, {len(fc)-len(fd)} test")
