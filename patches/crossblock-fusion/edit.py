from pathlib import Path
p=Path('minimax_h3.py');s=p.read_text()
a=s.index('class MiniMaxH3DiTBlock(');b=s.index('\ndef _fp32_param_names_in_model_order',a)
block=s[a:b]
block=block.replace('        block_adaln_params: tuple[tuple[torch.Tensor, ...], ...] | None = None,\n','''        block_adaln_params: tuple[tuple[torch.Tensor, ...], ...] | None = None,
        incoming_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_mlp_residual: bool = False,
''',1)
needle='        h_prequant = None\n        if _accepts_mxfp8_input(self.attn.qkv_proj):'
block=block.replace(needle,'''        h_prequant = None
        fused_incoming = False
        if incoming_residual is not None:
            previous_gate, previous_other = incoming_residual
            if (
                not _accepts_mxfp8_input(self.attn.qkv_proj)
                and MINIMAX_H3_NORM_MODULATE.is_enabled(self)
                and can_use_indexed_gate_rmsnorm_scale_shift(
                    residual, previous_gate, previous_other,
                    self.norm1.weight, shift_msa, scale_msa, combined_indices)
            ):
                h = indexed_gate_rmsnorm_scale_shift_(
                    residual, previous_gate, previous_other, self.norm1.weight,
                    shift_msa, scale_msa, combined_indices, self.norm1.eps)
                fused_incoming = True
            else:
                # Materialize the pending residual before the original norm path.
                residual = _modulate_gate(
                    residual, previous_gate, previous_other, combined_indices,
                    dtype=_BF16_DTYPE)
                x = residual
        if fused_incoming:
            pass
        elif _accepts_mxfp8_input(self.attn.qkv_proj):''',1)
needle='''            return _modulate_gate(
                residual, gate_mlp, self.mlp(h), combined_indices, dtype=_BF16_DTYPE
            )'''
block=block.replace(needle,'''            mlp_output = self.mlp(h)
            if defer_mlp_residual:
                return residual, gate_mlp, mlp_output
            return _modulate_gate(
                residual, gate_mlp, mlp_output, combined_indices, dtype=_BF16_DTYPE
            )''',1)
needle='''        return _modulate_gate(
            residual,
            gate_mlp,
            h,
            combined_indices,
            dtype=_BF16_DTYPE,
        )'''
block=block.replace(needle,'''        if defer_mlp_residual:
            return residual, gate_mlp, h
'''+needle,1)
s=s[:a]+block+s[b:]
start=s.index('            # With sequence parallelism, shard rows across the group')
stop=s.index('            if spectrum_on:',start)
part=s[start:stop]
part=part.replace('            for block in self.blocks:\n', '''            import os
            cross_fusion = os.environ.get("SGLANG_H3_FUSE_CROSS_BLOCK_NORM", "0") == "1"
            if cross_fusion and (
                spectrum_on or torch.is_grad_enabled() or torch.compiler.is_compiling()
                or is_layerwise_offloaded_module(self)
                or not all(type(block) is MiniMaxH3DiTBlock for block in self.blocks)
                or any(block.preserve_input_for_cache_dit for block in self.blocks)
            ):
                raise RuntimeError("Cross-block fusion requires eager, resident, unwrapped DiT inference without Spectrum/Cache-DiT")
            pending_residual = None
            for block_index, block in enumerate(self.blocks):
                cross_kwargs = (
                    dict(incoming_residual=pending_residual,
                         defer_mlp_residual=block_index < len(self.blocks)-1)
                    if cross_fusion else {}
                )
''',1)
part=part.replace('                    block_adaln_params=block_adaln_params,\n','                    block_adaln_params=block_adaln_params,\n                    **cross_kwargs,\n',1)
part+='''                if cross_fusion and block_index < len(self.blocks)-1:
                    hidden, pending_gate, pending_other = hidden
                    pending_residual = (pending_gate, pending_other)
'''
s=s[:start]+part+s[stop:]
p.write_text(s)
Path('minimax_h3_fp8.py').write_text(s+'\n'+Path('../sage-fp8-quality/instrument.py').read_text())
import py_compile
py_compile.compile('minimax_h3.py',doraise=True)
py_compile.compile('minimax_h3_fp8.py',doraise=True)
