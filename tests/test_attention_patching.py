import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from ranges.attention_patching import AttentionPatterns, copy_prompt, head_masks, preallocated_cache, rows_by_layer


def tiny_qwen3(seed: int) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    model.set_attn_implementation("eager")
    return model


def logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits


@torch.no_grad()
def test_no_patched_layer_reproduces_the_plain_forward_exactly():
    model = tiny_qwen3(0)
    ids = torch.randint(0, 128, (2, 10))
    plain = logits(model, ids)
    patterns = AttentionPatterns()
    with patterns.installed():
        with patterns.record() as own:
            recorded = logits(model, ids)
        with patterns.patch(own, rows_by_layer([(), ()], 3)):
            patched_nothing = logits(model, ids)
    assert torch.allclose(plain, recorded, atol=1e-5)  # grouped heads: same maths as eager, up to rounding
    assert torch.equal(recorded, patched_nothing)


@torch.no_grad()
def test_patching_with_own_patterns_is_a_no_op():
    model = tiny_qwen3(0)
    ids = torch.randint(0, 128, (2, 10))
    patterns = AttentionPatterns()
    with patterns.installed():
        with patterns.record() as own:
            plain = logits(model, ids)
        with patterns.patch(own, rows_by_layer([(0, 1, 2), (1,)], 3)):
            patched = logits(model, ids)
    assert torch.equal(plain, patched)


@torch.no_grad()
def test_each_row_takes_the_donor_only_in_its_own_layers():
    """Row 1 patched in layer 1 of a batch must equal that row run alone with layer 1 patched by hand."""
    model, donor_model = tiny_qwen3(0), tiny_qwen3(1)
    ids = torch.randint(0, 128, (1, 10)).repeat(3, 1)
    patterns = AttentionPatterns()
    with patterns.installed():
        with patterns.record() as donor:
            logits(donor_model, ids)
        with patterns.patch(donor, rows_by_layer([(), (1,), (0, 1, 2)], 3)):
            batch = logits(model, ids)
        with patterns.patch({1: donor[1][:1]}, {1: torch.tensor([True])}):
            alone_layer1 = logits(model, ids[:1])
        with patterns.record() as donor_layers_alone:
            donor_alone = logits(donor_model, ids[:1])
        plain = logits(model, ids[:1])
    assert torch.allclose(batch[0], plain[0], atol=1e-6)
    assert torch.allclose(batch[1], alone_layer1[0], atol=1e-6)
    assert not torch.allclose(batch[1], plain[0], atol=1e-3)
    assert not torch.allclose(batch[2], batch[1], atol=1e-3)
    assert torch.allclose(donor[0][:1], donor_layers_alone[0], atol=1e-6)
    assert donor_alone.shape == plain.shape


@torch.no_grad()
def test_one_recorded_prompt_broadcasts_to_every_row():
    model, donor_model = tiny_qwen3(0), tiny_qwen3(1)
    ids = torch.randint(0, 128, (1, 10))
    patterns = AttentionPatterns()
    with patterns.installed():
        with patterns.record() as donor:
            logits(donor_model, ids)
        with patterns.patch(donor, rows_by_layer([(2,), (2,)], 3)):
            shared = logits(model, ids.repeat(2, 1))
        with patterns.patch(donor, rows_by_layer([(2,)], 3)):
            single = logits(model, ids)
    assert torch.allclose(shared[0], single[0], atol=1e-6)
    assert torch.allclose(shared[1], single[0], atol=1e-6)


def test_rows_by_layer_leaves_out_unpatched_layers():
    rows = rows_by_layer([(), (2,), (0, 2)], 4)
    assert sorted(rows) == [0, 2]
    assert rows[0].tolist() == [False, False, True]
    assert rows[2].tolist() == [False, True, True]


@torch.no_grad()
def test_preallocated_cache_decodes_like_a_full_forward():
    """Prompts read at batch size 1, copied into rows of one preallocated cache, then two decoding steps."""
    model = tiny_qwen3(0)
    prompts = torch.randint(0, 128, (3, 10))
    following = torch.randint(0, 128, (3, 2))
    patterns = AttentionPatterns()
    with patterns.installed():
        cache = None
        for row, prompt in enumerate(prompts):
            single = DynamicCache()
            model(input_ids=prompt[None], past_key_values=single, use_cache=True)
            cache = cache or preallocated_cache(single, rows=3, capacity=16)
            copy_prompt(cache, row, single)
        model(input_ids=following[:, :1], past_key_values=cache, use_cache=True)
        step = model(input_ids=following[:, 1:], past_key_values=cache, use_cache=True).logits[:, -1]
        full = model(input_ids=torch.cat([prompts, following], 1), use_cache=False).logits[:, -1]
    assert cache.get_seq_length() == 12
    assert torch.allclose(step, full, atol=1e-5)


@torch.no_grad()
def test_one_prompt_copied_to_every_row():
    model = tiny_qwen3(0)
    prompt = torch.randint(0, 128, (1, 10))
    single = DynamicCache()
    model(input_ids=prompt, past_key_values=single, use_cache=True)
    cache = preallocated_cache(single, rows=2, capacity=12)
    copy_prompt(cache, slice(None), single)
    following = torch.tensor([[5], [7]])
    step = model(input_ids=following, past_key_values=cache, use_cache=True).logits[:, -1]
    full = model(input_ids=torch.cat([prompt.repeat(2, 1), following], 1), use_cache=False).logits[:, -1]
    assert torch.allclose(step, full, atol=1e-5)


@torch.no_grad()
def test_patterns_recorded_on_another_device_patch_the_same():
    model, donor_model = tiny_qwen3(0), tiny_qwen3(1)
    ids = torch.randint(0, 128, (1, 10))
    patterns = AttentionPatterns()
    with patterns.installed():
        with patterns.record("cpu") as donor:
            logits(donor_model, ids)
        assert donor[0].device.type == "cpu"
        with patterns.record(layers={2}) as only_last:
            logits(donor_model, ids)
        assert list(only_last) == [2] and torch.equal(only_last[2].cpu(), donor[2])
        with patterns.patch(donor, rows_by_layer([(0, 1)], 3)):
            patched = logits(model, ids)
        with patterns.record() as donor_again:
            logits(donor_model, ids)
        with patterns.patch(donor_again, rows_by_layer([(0, 1)], 3)):
            again = logits(model, ids)
    assert torch.equal(patched, again)


@torch.no_grad()
def test_head_patch_changes_only_that_head_output():
    """Patching head 1 of layer 0 must equal a hand-built donor that differs from the model's own only in head 1."""
    model, donor_model = tiny_qwen3(0), tiny_qwen3(1)
    ids = torch.randint(0, 128, (1, 10))
    patterns = AttentionPatterns()
    with patterns.installed():
        with patterns.record() as own:
            plain = logits(model, ids)
        with patterns.record() as donor:
            logits(donor_model, ids)
        mixed = own[0].clone()
        mixed[:, 1] = donor[0][:, 1]
        with patterns.patch({0: mixed}, rows_by_layer([(0,)], 3)):
            by_hand = logits(model, ids)
        masks = head_masks([{0: (1,)}, {0: None}, {}], 3, 4)
        with patterns.patch(donor, masks):
            batch = logits(model, ids.repeat(3, 1))
        with patterns.patch(donor, rows_by_layer([(0,)], 3)):
            whole_layer = logits(model, ids)
    assert torch.allclose(batch[0], by_hand[0], atol=1e-6)
    assert torch.allclose(batch[1], whole_layer[0], atol=1e-6)
    assert torch.allclose(batch[2], plain[0], atol=1e-6)
    assert not torch.allclose(batch[0], plain[0], atol=1e-4)


def test_head_masks_mark_chosen_heads():
    masks = head_masks([{2: (0, 3)}, {2: None, 0: (1,)}, {}], 3, 4)
    assert sorted(masks) == [0, 2]
    assert masks[2].tolist() == [[True, False, False, True], [True] * 4, [False] * 4]
    assert masks[0].tolist() == [[False] * 4, [False, True, False, False], [False] * 4]
