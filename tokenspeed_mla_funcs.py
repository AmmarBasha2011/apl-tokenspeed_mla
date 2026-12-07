"""مولّد تلقائياً — مكتبة tokenspeed_mla لـ APL.

مكتبة tokenspeed_mla للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية tokenspeed_mla، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TOKENSPEED_MLA_FUNCS = {
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_ابلي_يكسب_اند_كفت_جديد": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.apply_exp_and_cvt_new",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_تشيك_سوبورتيد_دتيبيس": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.check_supported_dtypes",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_تشيك_ينفاليد_شاب": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.check_invalid_shape",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_جلب_سكيب_سوفتماكس_علم": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.get_skip_softmax_flag",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_سوفتماكس": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.softmax",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_سوفتماكس_ستيب": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.softmax_step",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كالكولات_سكيب_سوفتماكس_علم": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.calculate_skip_softmax_flag",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كان_يمبليمينت": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.can_implement",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كف_برودوسير_حدّث_تكس_اكوير_اند_ادفانك": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.kv_producer_update_tx_acquire_and_advance",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كوريكتيون_ريسكال": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.correction_rescale",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كوريكتيون_يبيلوج": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.correction_epilog",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كوريكتيون_يمبتي_ك_يبيلوج": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.correction_empty_k_epilog",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_كيرنيل": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.kernel",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_ما_بف": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.mma_pv",
    "توكينسبيد_ملا_فمها_بلاكويل_فوسيد_مولتي_رأس_اتينتيون_فوروارد_ما_قك": "tokenspeed_mla.fmha.BlackwellFusedMultiHeadAttentionForward.mma_qk",
    "توكينسبيد_ملا_فمها_سم_107_روبين_فوسيد_مولتي_رأس_اتينتيون_فوروارد": "tokenspeed_mla.fmha_sm107.RubinFusedMultiHeadAttentionForward",
    "توكينسبيد_ملا_فمها_شغّل": "tokenspeed_mla.fmha.run",
    "توكينسبيد_ملا_فمها_ماك_ثريد_كوبيراتيف_جمّع": "tokenspeed_mla.fmha.make_thread_cooperative_group",
    "توكينسبيد_ملا_فمها_هيلبيرس_إنشاء_فمها_ستاتيك_تيل_ستشيدولير": "tokenspeed_mla.fmha_helpers.create_fmha_static_tile_scheduler",
    "توكينسبيد_ملا_فمها_هيلبيرس_إنشاء_فمها_ستاتيك_تيل_ستشيدولير_بارامس": "tokenspeed_mla.fmha_helpers.create_fmha_static_tile_scheduler_params",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير": "tokenspeed_mla.fmha_helpers.FmhaStaticTileScheduler",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير_ادفانك_إلى_التالي_ورك": "tokenspeed_mla.fmha_helpers.FmhaStaticTileScheduler.advance_to_next_work",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير_بارامس": "tokenspeed_mla.fmha_helpers.FmhaStaticTileSchedulerParams",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير_تشيك_فاليد_ورك_فور_سيقلين_ق": "tokenspeed_mla.fmha_helpers.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير_جلب_جريد_شاب": "tokenspeed_mla.fmha_helpers.FmhaStaticTileScheduler.get_grid_shape",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير_جلب_كورينت_ورك": "tokenspeed_mla.fmha_helpers.FmhaStaticTileScheduler.get_current_work",
    "توكينسبيد_ملا_فمها_هيلبيرس_فمها_ستاتيك_تيل_ستشيدولير_ينيتيال_ورك_تيل_معلومات": "tokenspeed_mla.fmha_helpers.FmhaStaticTileScheduler.initial_work_tile_info",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك": "tokenspeed_mla.fmha_helpers.FusedMask",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_ابلي_ماسك": "tokenspeed_mla.fmha_helpers.FusedMask.apply_mask",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_تريب_بدء": "tokenspeed_mla.fmha_helpers.FusedMask.get_trip_start",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_تريب_عدد": "tokenspeed_mla.fmha_helpers.FusedMask.get_trip_count",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_تريلينج_ماسك_يد": "tokenspeed_mla.fmha_helpers.FusedMask.get_trailing_mask_id",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_ليدينج_ماسك_يد": "tokenspeed_mla.fmha_helpers.FusedMask.get_leading_mask_id",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_ماسكيد_تريلينج_عدد": "tokenspeed_mla.fmha_helpers.FusedMask.get_masked_trailing_count",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_ماسكيد_ليدينج_عدد": "tokenspeed_mla.fmha_helpers.FusedMask.get_masked_leading_count",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_ماسكيد_معلومات": "tokenspeed_mla.fmha_helpers.FusedMask.get_masked_info",
    "توكينسبيد_ملا_فمها_هيلبيرس_فوسيد_ماسك_جلب_ونماسكيد_تريب_عدد": "tokenspeed_mla.fmha_helpers.FusedMask.get_unmasked_trip_count",
    "توكينسبيد_ملا_فمها_هيلبيرس_كفت_ف_32_كس_4_إلى_ف_8_كس_4": "tokenspeed_mla.fmha_helpers.cvt_f32x4_to_f8x4",
    "توكينسبيد_ملا_فمها_هيلبيرس_كفت_ف_32_كس_4_إلى_ف_8_كس_4_باك_ي_32": "tokenspeed_mla.fmha_helpers.cvt_f32x4_to_f8x4_pack_i32",
    "توكينسبيد_ملا_فمها_هيلبيرس_كومبوت_جريد": "tokenspeed_mla.fmha_helpers.compute_grid",
    "توكينسبيد_ملا_فمها_هيلبيرس_ماسك_ينوم": "tokenspeed_mla.fmha_helpers.MaskEnum",
    "توكينسبيد_ملا_فمها_هيلبيرس_يكس_2_يمولاتيون_باكيد_ف_32_كس_2": "tokenspeed_mla.fmha_helpers.ex2_emulation_packed_f32x2",
    "توكينسبيد_ملا_ملا_بريفيل_توكينسبيد_ملا_بريفيل": "tokenspeed_mla.mla_prefill.tokenspeed_mla_prefill",
    "توكينسبيد_ملا_ملا_بريفيل_وارموب_كومبيل_بريفيل": "tokenspeed_mla.mla_prefill.warmup_compile_prefill",
    "توكينسبيد_ملا_ملا_ديكود_توكينسبيد_ملا_ديكود": "tokenspeed_mla.mla_decode.tokenspeed_mla_decode",
    "توكينسبيد_ملا_ملا_ديكود_توكينسبيد_ملا_ديكود_قسّم_كفس": "tokenspeed_mla.mla_decode.tokenspeed_mla_decode_split_kvs",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_اكتب_يمبتي_اوتبوت": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.write_empty_output",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_جلب_قسّم_كف": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.get_split_kv",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_جلب_قسّم_كف_سيمبليفيد": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.get_split_kv_simplified",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_جلب_ك_تيل_عدد": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.get_k_tile_count",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_جلب_كوريكتيون_عامل": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.get_correction_factor",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_جلب_وركسباك_حجم": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.get_workspace_size",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_حمّل_باج_تابل": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.load_page_table",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_حمّل_تما": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.load_tma",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_حمّل_تما_ف_واحد_ك_تيل": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.load_tma_v_one_k_tile",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_حمّل_تما_قك_واحد_ك_تيل": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.load_tma_qk_one_k_tile",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ريدوكتيون_كيرنيل": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.reduction_kernel",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ريسكال": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.rescale",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_سوفتماكس": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.softmax",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_قسّم_كف_كيرنيل": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.split_kv_kernel",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_كان_يمبليمينت": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.can_implement",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_كوريكتيون": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.correction",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_كومبوت": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.compute",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ما": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.mma",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ما_بف": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.mma_pv",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ما_قك": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.mma_qk",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_اند_ينيت_ب_كور_بيبيلين": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_p_cor_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_اند_ينيت_ب_ما_بيبيلين": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_p_mma_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_اند_ينيت_حمّل_بت_بيبيلين": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_load_pt_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_اند_ينيت_حمّل_قكف_بيبيلين": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_load_qkv_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_اند_ينيت_ما_س_بيبيلين": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_mma_s_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_اند_ينيت_ما_و_بيبيلين": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_mma_o_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ماك_باجيد_تيليد_تما_اتوم": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.make_paged_tiled_tma_atom",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_يبيلوجوي": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.epilogue",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_يكستشانج_ب_كور_ميتاداتا": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.exchange_p_cor_metadata",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_16_ينيتياليز_وركسباك": "tokenspeed_mla.mla_decode_fp16.BlackwellMultiHeadLatentAttentionForwardFP16.initialize_workspace",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_شغّل": "tokenspeed_mla.mla_decode_fp16.run",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_اكتب_يمبتي_اوتبوت": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.write_empty_output",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_قسّم_كف": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.get_split_kv",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_قسّم_كف_سيمبليفيد": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.get_split_kv_simplified",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_ك_تيل_عدد": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.get_k_tile_count",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_كوريكتيون_عامل": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.get_correction_factor",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_وركسباك_حجم": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.get_workspace_size",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ف": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.load_tma_v",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ف_واحد_ك_تيل": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.load_tma_v_one_k_tile",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ق": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.load_tma_q",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ك": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.load_tma_k",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ك_واحد_ك_تيل": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.load_tma_k_one_k_tile",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ريدوكتيون_كيرنيل": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.reduction_kernel",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ريسكال": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.rescale",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_سوفتماكس": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.softmax",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_قسّم_كف_كيرنيل": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.split_kv_kernel",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_كان_يمبليمينت": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.can_implement",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_كوريكتيون": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.correction",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_كومبوت": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.compute",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.mma",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_بف": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.mma_pv",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_قك": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.mma_qk",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_ب_كور_بيبيلين": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_p_cor_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_ب_ما_بيبيلين": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_p_mma_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_حمّل_قكف_بيبيلين": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_load_qkv_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_ما_س_بيبيلين": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_mma_s_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_ما_و_بيبيلين": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_mma_o_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_باجيد_تيليد_تما_اتوم": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.make_paged_tiled_tma_atom",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_يبيلوجوي": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.epilogue",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_يكستشانج_ب_كور_ميتاداتا": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.exchange_p_cor_metadata",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_بلاكويل_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ينيتياليز_وركسباك": "tokenspeed_mla.mla_decode_fp8.BlackwellMultiHeadLatentAttentionForwardFP8.initialize_workspace",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_تكجين_05_ما_وس_ف_8_ف_6_ف_4_واحد": "tokenspeed_mla.mla_decode_fp8.tcgen05_mma_ws_f8f6f4_one",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_ديكود_ورك_ي": "tokenspeed_mla.mla_decode_fp8_sm107.decode_work_y",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_انتظار_ب_لوكال_ريدي": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.wait_p_local_ready",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_بريفيريد_كلك_برودوسير": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.preferred_clc_producer",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_بريفيريد_كيرنيل_بودي": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.preferred_kernel_body",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_قسّم_كف": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.get_split_kv",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_ك_تيل_عدد": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.get_k_tile_count",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_كلك_ورك": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.get_clc_work",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_كوريكتيون_عامل": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.get_correction_factor",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_جلب_وركسباك_حجم": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.get_workspace_size",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ف": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.load_tma_v",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_ف_واحد_ك_تيل": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.load_tma_v_one_k_tile",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_قك": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.load_tma_qk",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_حمّل_تما_قك_واحد_ك_تيل": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.load_tma_qk_one_k_tile",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ريدوكتيون_كيرنيل": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.reduction_kernel",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ريسكال": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.rescale",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_سوفتماكس": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.softmax",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_كان_يمبليمينت": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.can_implement",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_كوريكتيون": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.correction",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_كومبوت": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.compute",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_بف": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.mma_pv",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_بف_بير": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.mma_pv_peer",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_بف_وارب_بودي": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.mma_pv_warp_body",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_قك": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.mma_qk",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ما_قك_وارب_بودي": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.mma_qk_warp_body",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_حمّل_قكف_بيبيلين": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.make_and_init_load_qkv_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_كلك_بيبيلين": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.make_and_init_clc_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_ما_س_بيبيلين": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.make_and_init_mma_s_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_اند_ينيت_ما_و_بيبيلين": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.make_and_init_mma_o_pipeline",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_باجيد_تيليد_تما_اتوم": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.make_paged_tiled_tma_atom",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ماك_كلك_كونسومير": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.make_clc_consumer",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ميكسيد_قسّم_كف_كيرنيل": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.mixed_split_kv_kernel",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_يبيلوجوي": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.epilogue",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_يكستشانج_ب_كور_ميتاداتا": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.exchange_p_cor_metadata",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_سم_107_مولتي_رأس_لاتينت_اتينتيون_فوروارد_FP_8_ينيتياليز_وركسباك": "tokenspeed_mla.mla_decode_fp8_sm107.Sm107MultiHeadLatentAttentionForwardFP8.initialize_workspace",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_شغّل": "tokenspeed_mla.mla_decode_fp8.run",
    "توكينسبيد_ملا_ملا_هيلبيرس_MLA_ستاتيك_تيل_ستشيدولير": "tokenspeed_mla.mla_helpers.MLAStaticTileScheduler",
    "توكينسبيد_ملا_ملا_هيلبيرس_MLA_ستاتيك_تيل_ستشيدولير_ادفانك_إلى_التالي_ورك": "tokenspeed_mla.mla_helpers.MLAStaticTileScheduler.advance_to_next_work",
    "توكينسبيد_ملا_ملا_هيلبيرس_MLA_ستاتيك_تيل_ستشيدولير_بارامس": "tokenspeed_mla.mla_helpers.MLAStaticTileSchedulerParams",
    "توكينسبيد_ملا_ملا_هيلبيرس_MLA_ستاتيك_تيل_ستشيدولير_جلب_جريد_شاب": "tokenspeed_mla.mla_helpers.MLAStaticTileScheduler.get_grid_shape",
    "توكينسبيد_ملا_ملا_هيلبيرس_MLA_ستاتيك_تيل_ستشيدولير_جلب_كورينت_ورك": "tokenspeed_mla.mla_helpers.MLAStaticTileScheduler.get_current_work",
    "توكينسبيد_ملا_ملا_هيلبيرس_MLA_ستاتيك_تيل_ستشيدولير_ينيتيال_ورك_تيل_معلومات": "tokenspeed_mla.mla_helpers.MLAStaticTileScheduler.initial_work_tile_info",
    "توكينسبيد_ملا_ملا_هيلبيرس_إنشاء_ملا_ستاتيك_تيل_ستشيدولير": "tokenspeed_mla.mla_helpers.create_mla_static_tile_scheduler",
    "توكينسبيد_ملا_ملا_هيلبيرس_إنشاء_ملا_ستاتيك_تيل_ستشيدولير_بارامس": "tokenspeed_mla.mla_helpers.create_mla_static_tile_scheduler_params",
    "توكينسبيد_ملا_ملا_هيلبيرس_جلب_ملا_ديكود_ارتش": "tokenspeed_mla.mla_helpers.get_mla_decode_arch",
    "توكينسبيد_ملا_ملا_هيلبيرس_جلب_ملا_ديكود_فولد_سق_عامل": "tokenspeed_mla.mla_helpers.get_mla_decode_fold_sq_factor",
    "توكينسبيد_ملا_ملا_هيلبيرس_سم_107_أضف_باكيد_ف_16_كس_2_و_32": "tokenspeed_mla.mla_helpers_sm107.add_packed_f16x2_u32",
    "توكينسبيد_ملا_ملا_هيلبيرس_سم_107_باك_ف_16_كس_2": "tokenspeed_mla.mla_helpers_sm107.pack_f16x2",
    "توكينسبيد_ملا_ملا_هيلبيرس_سم_107_ريدوك_مجموع_باكيد_ف_16_كس_2_إلى_ف_32": "tokenspeed_mla.mla_helpers_sm107.reduce_sum_packed_f16x2_to_f32",
    "توكينسبيد_ملا_ملا_هيلبيرس_سم_107_سوفتماكس_ف_32_كس_4_إلى_ف_16_كس_2_كس_2_اند_ي_4_م_3_كس_4": "tokenspeed_mla.mla_helpers_sm107.softmax_f32x4_to_f16x2x2_and_e4m3x4",
    "توكينسبيد_ملا_ملا_هيلبيرس_سيل_ديف": "tokenspeed_mla.mla_helpers.ceil_div",
    "توكينسبيد_ملا_ملا_هيلبيرس_سيليكت_ملا_ديكود_تيليرس": "tokenspeed_mla.mla_helpers.select_mla_decode_tilers",
    "توكينسبيد_ملا_ملا_هيلبيرس_كومباكت_قسّم_بلوك_كورد": "tokenspeed_mla.mla_helpers.compact_split_block_coord",
    "توكينسبيد_ملا_ملا_هيلبيرس_كومباكت_قسّم_جريد": "tokenspeed_mla.mla_helpers.compact_split_grid",
    "توكينسبيد_ملا_ملا_هيلبيرس_كومبوت_ق_تيل_لياوت": "tokenspeed_mla.mla_helpers.compute_q_tile_layout",
    "توكينسبيد_ملا_ملا_هيلبيرس_ماك_كومباكت_قسّم_وركسباك": "tokenspeed_mla.mla_helpers.make_compact_split_workspace",
    "توكينسبيد_ملا_ملا_هيلبيرس_ورك_تيل_معلومات": "tokenspeed_mla.mla_helpers.WorkTileInfo",
    "توكينسبيد_ملا_ملا_هيلبيرس_وفسيت_قسّم_وركسباك": "tokenspeed_mla.mla_helpers.offset_split_workspace",
    "توكينسبيد_ملا_وتيلس_تورتش_إلى_كوتلاس_دتيب": "tokenspeed_mla.utils.torch_to_cutlass_dtype",
    "توكينسبيد_ملا_وتيلس_جلب_كوتلاس_دتيب": "tokenspeed_mla.utils.get_cutlass_dtype",
    "توكينسبيد_ملا_وتيلس_جلب_هاردوار_معلومات": "tokenspeed_mla.utils.get_hardware_info",
    "توكينسبيد_ملا_وتيلس_سيل_ديف": "tokenspeed_mla.utils.ceil_div",
    "توكينسبيد_ملا_وتيلس_ماك_بتر": "tokenspeed_mla.utils.make_ptr",
}

TOKENSPEED_MLA_CONSTS = {
    "توكينسبيد_ملا_PER_ريكويست_SPLIT_KV_كاباسيتي": "tokenspeed_mla.PER_REQUEST_SPLIT_KV_CAPACITY",
    "توكينسبيد_ملا_ملا_بريفيل_LOG2_E": "tokenspeed_mla.mla_prefill.LOG2_E",
    "توكينسبيد_ملا_ملا_ديكود_MAX_سبليتس": "tokenspeed_mla.mla_decode.MAX_SPLITS",
    "توكينسبيد_ملا_ملا_ديكود_PER_ريكويست_SPLIT_KV_كاباسيتي": "tokenspeed_mla.mla_decode.PER_REQUEST_SPLIT_KV_CAPACITY",
    "توكينسبيد_ملا_ملا_ديكود_SM107_MLA_M_TILE": "tokenspeed_mla.mla_decode.SM107_MLA_M_TILE",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_LOG2_E": "tokenspeed_mla.mla_decode_fp16.LOG2_E",
    "توكينسبيد_ملا_ملا_ديكود_فب_16_MAX_سبليتس": "tokenspeed_mla.mla_decode_fp16.MAX_SPLITS",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_LOG2_E": "tokenspeed_mla.mla_decode_fp8.LOG2_E",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_MAX_سبليتس": "tokenspeed_mla.mla_decode_fp8.MAX_SPLITS",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_LOG2_E": "tokenspeed_mla.mla_decode_fp8_sm107.LOG2_E",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_MAX_سبليتس": "tokenspeed_mla.mla_decode_fp8_sm107.MAX_SPLITS",
    "توكينسبيد_ملا_ملا_ديكود_فب_8_سم_107_SM107_MLA_M_TILE": "tokenspeed_mla.mla_decode_fp8_sm107.SM107_MLA_M_TILE",
    "توكينسبيد_ملا_ملا_هيلبيرس_LOG2_E": "tokenspeed_mla.mla_helpers.LOG2_E",
    "توكينسبيد_ملا_ملا_هيلبيرس_MAX_سبليتس": "tokenspeed_mla.mla_helpers.MAX_SPLITS",
}

IMPORT_MODULES = ['tokenspeed_mla', 'tokenspeed_mla.fmha', 'tokenspeed_mla.fmha_helpers', 'tokenspeed_mla.fmha_sm107', 'tokenspeed_mla.mla_decode', 'tokenspeed_mla.mla_decode_fp16', 'tokenspeed_mla.mla_decode_fp8', 'tokenspeed_mla.mla_decode_fp8_sm107', 'tokenspeed_mla.mla_helpers', 'tokenspeed_mla.mla_helpers_sm107', 'tokenspeed_mla.mla_kv_pack_quantize_fp8', 'tokenspeed_mla.mla_prefill', 'tokenspeed_mla.utils']
IMPORT_CHECK = r"(?<![\w.])(?:tokenspeed_mla)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TOKENSPEED_MLA_HELP = [
    "# tokenspeed_mla - مكتبة tokenspeed_mla للغة APL",
]

_TOKENSPEED_MLA_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _tokenspeed_mla_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TOKENSPEED_MLA_CONSTS:
        return TOKENSPEED_MLA_CONSTS[word]
    if word in TOKENSPEED_MLA_FUNCS:
        return TOKENSPEED_MLA_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TOKENSPEED_MLA_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TOKENSPEED_MLA_TOKEN.sub(_tokenspeed_mla_replace, text)
