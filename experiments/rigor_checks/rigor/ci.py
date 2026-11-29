import pandas as pd,glob,sys,numpy as np
R=sys.argv[1]
fs=[f for f in sorted(glob.glob(R+'/*.csv')) if not f.split('/')[-1].startswith('check')]
E=pd.concat([pd.read_csv(f).assign(file=f.split('/')[-1]) for f in fs]); E=E[E.status=='ok'].copy()
E['lock']=E.sm_lock_mhz.fillna(0).astype(int)
E=E[~E.file.str.contains('_clk_')]
def rows(w,v,N,M=None,lock=0):
    x=E[(E.workload==w)&(E.variant==v)&(E.N==N)&(E.lock==lock)]
    if M is not None: x=x[x.M==M]
    return x
def cmp(label,w,a,b,N,M=None,wb=None):
    A=rows(w,a,N,M); B=rows(wb or w,b,N,M)
    if len(A)==0 or len(B)==0: print('MISSING',label,len(A),len(B)); return
    # pair by repeat within same run_id+file
    ja=A.groupby(['file','repeat']).energy_per_call_j.mean(); jb=B.groupby(['file','repeat']).energy_per_call_j.mean()
    j=pd.concat([ja,jb],axis=1,keys=['a','b']).dropna()
    r=(j.a/j.b-1)*100
    cva=A.energy_per_call_j.std()/A.energy_per_call_j.mean()*100; cvb=B.energy_per_call_j.std()/B.energy_per_call_j.mean()*100
    med=(A.energy_per_call_j.median()/B.energy_per_call_j.median()-1)*100
    print(f'{label:48s} n={len(r)} median-ratio {med:+6.1f}%  paired per-repeat {r.min():+6.1f} .. {r.max():+6.1f}%  CV a {cva:.1f}% b {cvb:.1f}%  [{A.energy_per_call_j.median()*1e3:.1f} vs {B.energy_per_call_j.median()*1e3:.1f} mJ]')
    return r
for N in (1024,2048,4096,8192): cmp(f'A10d vs A9 D64 S={N}','attn_d64','A10d_br128_x4','A9_exp2_sync',N)
for N in (2048,4096): cmp(f'A10d vs A9 D128c S={N}','attn_d128_causal','A10d_br128_x4','A9_exp2_sync',N)
for N in (2048,4096): cmp(f'A10d vs flash D128c S={N}','attn_d128_causal','A10d_br128_x4','torch_flash_fp16',N)
for N in (2048,4096): cmp(f'A10d vs cuDNN D128c S={N}','attn_d128_causal','A10d_br128_x4','torch_cudnn_fp16',N)
cmp('A10d vs flash D64 S=4096','attn_d64','A10d_br128_x4','torch_flash_fp16',4096)
for N in (4096,16384,32768): cmp(f'D7 vs D4 decode_gqa L={N}','decode_gqa','D7_fp8_unroll2','D4_gqa',N)
for N in (4096,16384,32768): cmp(f'D7 vs torch SDPA decode_gqa L={N}','decode_gqa','D7_fp8_unroll2','torch_sdpa_fp16',N)
cmp('D7 vs D4 decode_mha L=4096','decode_mha','D7_fp8_unroll2','D4_gqa',4096)
cmp('fused A10d vs unfused A9 layer_prefill','layer_prefill','fused_A10d_br128_x4','unfused_A9',2048)
cmp('fused A10d vs unfused A9 layer_prefill_llama','layer_prefill_llama','fused_A10d_br128_x4','unfused_A9',2048)
cmp('D7 vs D4 layer_decode','layer_decode','D7_fp8_unroll2','D4_gqa',4096)
cmp('D7 vs D4 layer_decode_llama','layer_decode_llama','D7_fp8_unroll2','D4_gqa',4096)
for N in (4,12,35):
    cmp(f'coloc split32 vs serial_D6 N={N}','coloc','split_d32_D6','serial_D6',N)
    cmp(f'coloc split32 vs serial_D4 N={N}','coloc','split_d32_D6','serial_D4',N)
    cmp(f'stacked split32_D7 vs coloc serial_D4 N={N}','coloc_stacked','split_d32_D7','serial_D4',N,wb='coloc')
cmp('coloc_llama split32 vs serial N=12','coloc_llama','split_d32_D6','serial_D6',12)
for N in (1,3,8): cmp(f'pair split32 vs serial N={N}','coloc_pair','split_d32','serial',N)
for N in (4096,32768): cmp(f'softmax S3 b1024 vs b256 N={N}','softmax','S3_block_shfl/b1024','S3_block_shfl/b256',N)
