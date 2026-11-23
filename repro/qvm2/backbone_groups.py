ORIGINAL_BACKBONES = ('moment_detr', 'cg_detr', 'sim_detr')
ADDITIONAL_BACKBONES = ('eatr', 'qd_detr', 'bm_detr', 'bam_detr', 'uvcom')
BACKBONE_GROUPS = {
    'original': ORIGINAL_BACKBONES,
    'additional': ADDITIONAL_BACKBONES,
    'all': ORIGINAL_BACKBONES + ADDITIONAL_BACKBONES,
}
METHODS = ('baseline', 'dmma')
