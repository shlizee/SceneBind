#!/usr/bin/env python3
"""Freeze/unfreeze setup for training from scratch."""


def freeze_scratch_setup(model, freeze_alignment=True):
    """Freeze only backbone encoders; everything else trainable from scratch.

    Frozen:
        - M2D backbone + clip_adapter (pretrained audio encoder)
        - audio_proj alignment if freeze_alignment=True
        - Old sub-model per-modal spatial heads (bypassed by wrapper's shared heads)
        - SigLIP2 text encoder + text_projection (pretrained text backbone)

    Trainable:
        - SELDNet + seld_patch_proj (audio binaural spatial features)
        - sem_decoders (audio + visual, 1 layer each)
        - spatial_decoders + spatial_norms (audio + visual, 1 layer each)
        - Cached text adapter for pretrained SigLIP2 embeddings when enabled
        - Wrapper per-modal spatial projections (audio_azi_proj, visual_azi_proj, etc.)
        - Shared azi/elev/dist classification heads (14/5/4 classes, used by audio+visual)
        - Text sem_proj + text azi/elev/dist heads (separate but same class counts)
    """
    am = model.audio_model
    vm = model.visual_model

    # --- Freeze audio backbone ---
    for p in am.m2d.parameters():
        p.requires_grad = False
    for p in am.audio_proj.parameters():
        p.requires_grad = not freeze_alignment
    if hasattr(am, "clip_adapter"):
        for p in am.clip_adapter.parameters():
            p.requires_grad = False

    # --- Trainable: SELDNet, decoders, norms ---
    for p in am.seldnet.parameters():
        p.requires_grad = True
    for p in am.seld_patch_proj.parameters():
        p.requires_grad = True
    for dec in [am.sem_decoder, vm.sem_decoder]:
        for p in dec.parameters():
            p.requires_grad = True
    for mod in [
        am.spatial_decoder,
        am.spatial_norm,
        vm.spatial_decoder,
        vm.spatial_norm,
    ]:
        for p in mod.parameters():
            p.requires_grad = True

    # --- Sub-model spatial heads: ALSO trainable from scratch ---
    # (In finetune mode these were frozen because wrapper heads replaced them,
    #  but from scratch they need to train too — used by RIR audio-only path
    #  and validation which calls sub-model forward directly)
    for mod in [
        am.azi_proj,
        am.elev_proj,
        am.dist_proj,
        am.azi_head,
        am.elev_head,
        am.dist_head,
        vm.azi_proj,
        vm.elev_proj,
        vm.dist_proj,
        vm.azi_head,
        vm.elev_head,
        vm.dist_head,
    ]:
        for p in mod.parameters():
            p.requires_grad = True

    # --- Trainable: wrapper shared proj + heads ---
    for mod in [
        model.audio_azi_proj,
        model.audio_elev_proj,
        model.audio_dist_proj,
        model.visual_azi_proj,
        model.visual_elev_proj,
        model.visual_dist_proj,
        model.shared_azi_head,
        model.shared_elev_head,
        model.shared_dist_head,
    ]:
        for p in mod.parameters():
            p.requires_grad = True

    if getattr(model, "text_adapter", None) is not None:
        for p in model.text_adapter.parameters():
            p.requires_grad = True

    # --- Text model ---
    if model.text_model is not None:
        for p in model.text_model.text_model.parameters():
            p.requires_grad = False
        if model.text_model.text_projection is not None:
            for p in model.text_model.text_projection.parameters():
                p.requires_grad = False
        for mod in [
            model.text_model.sem_proj,
            model.text_model.azi_proj,
            model.text_model.elev_proj,
            model.text_model.dist_proj,
            model.text_model.azi_head,
            model.text_model.elev_head,
            model.text_model.dist_head,
        ]:
            for p in mod.parameters():
                p.requires_grad = True

    # --- Print breakdown ---
    def _count(module):
        return sum(p.numel() for p in module.parameters())

    def _count_train(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'='*60}")
    print(f"  Freeze Setup (from scratch)")
    print(f"{'='*60}")
    print(f"  {'Component':<35s} {'Params':>12s} {'Trainable':>12s}")
    print(f"  {'-'*35} {'-'*12} {'-'*12}")
    print(f"  {'M2D backbone':<35s} {_count(am.m2d):>12,d} {'frozen':>12s}")
    audio_proj_status = (
        "frozen" if _count_train(am.audio_proj) == 0 else f"{_count_train(am.audio_proj):,}"
    )
    print(
        f"  {'audio_proj (alignment)':<35s} {_count(am.audio_proj):>12,d} {audio_proj_status:>12s}"
    )
    print(
        f"  {'SELDNet + seld_patch_proj':<35s} {_count(am.seldnet)+_count(am.seld_patch_proj):>12,d} {_count_train(am.seldnet)+_count_train(am.seld_patch_proj):>12,d}"
    )
    print(
        f"  {'Audio sem_decoder (1 layer)':<35s} {_count(am.sem_decoder):>12,d} {_count_train(am.sem_decoder):>12,d}"
    )
    print(
        f"  {'Audio spatial_decoder (1 layer)':<35s} {_count(am.spatial_decoder)+_count(am.spatial_norm):>12,d} {_count_train(am.spatial_decoder)+_count_train(am.spatial_norm):>12,d}"
    )
    print(
        f"  {'Visual sem_decoder (1 layer)':<35s} {_count(vm.sem_decoder):>12,d} {_count_train(vm.sem_decoder):>12,d}"
    )
    print(
        f"  {'Visual spatial_decoder (1 layer)':<35s} {_count(vm.spatial_decoder)+_count(vm.spatial_norm):>12,d} {_count_train(vm.spatial_decoder)+_count_train(vm.spatial_norm):>12,d}"
    )
    # Sub-model spatial heads
    sub_heads_params = sum(
        _count(m)
        for m in [
            am.azi_proj,
            am.elev_proj,
            am.dist_proj,
            am.azi_head,
            am.elev_head,
            am.dist_head,
            vm.azi_proj,
            vm.elev_proj,
            vm.dist_proj,
            vm.azi_head,
            vm.elev_head,
            vm.dist_head,
        ]
    )
    sub_heads_train = sum(
        _count_train(m)
        for m in [
            am.azi_proj,
            am.elev_proj,
            am.dist_proj,
            am.azi_head,
            am.elev_head,
            am.dist_head,
            vm.azi_proj,
            vm.elev_proj,
            vm.dist_proj,
            vm.azi_head,
            vm.elev_head,
            vm.dist_head,
        ]
    )
    print(
        f"  {'Sub-model spatial heads':<35s} {sub_heads_params:>12,d} {sub_heads_train:>12,d}"
    )
    if getattr(model, "text_adapter", None) is not None:
        print(
            f"  {'Cached text adapter':<35s} {_count(model.text_adapter):>12,d} {_count_train(model.text_adapter):>12,d}"
        )
    print(
        f"  {'Wrapper shared proj + heads':<35s} {sum(_count(m) for m in [model.audio_azi_proj, model.audio_elev_proj, model.audio_dist_proj, model.visual_azi_proj, model.visual_elev_proj, model.visual_dist_proj, model.shared_azi_head, model.shared_elev_head, model.shared_dist_head]):>12,d} {'all':>12s}"
    )
    if model.text_model is not None:
        tm = model.text_model
        print(
            f"  {'SigLIP2 text encoder':<35s} {_count(tm.text_model):>12,d} {'frozen':>12s}"
        )
        print(
            f"  {'Text sem_proj + spatial heads':<35s} {_count(tm.sem_proj)+_count(tm.azi_proj)+_count(tm.elev_proj)+_count(tm.dist_proj)+_count(tm.azi_head)+_count(tm.elev_head)+_count(tm.dist_head):>12,d} {_count_train(tm.sem_proj)+_count_train(tm.azi_proj)+_count_train(tm.elev_proj)+_count_train(tm.dist_proj)+_count_train(tm.azi_head)+_count_train(tm.elev_head)+_count_train(tm.dist_head):>12,d}"
        )
    print(f"  {'-'*35} {'-'*12} {'-'*12}")
    print(f"  {'TOTAL':<35s} {total:>12,d} {trainable:>12,d}")
    print(f"  {'Frozen':<35s} {'':>12s} {total-trainable:>12,d}")
    print(f"{'='*60}\n")
