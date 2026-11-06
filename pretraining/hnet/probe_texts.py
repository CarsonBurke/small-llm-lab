"""Fixed texts a run chunks at every evaluation, so its chunking can be followed over training.

These are the texts of the Cartesia blog's Figure 9 (the H-Net paper's abstract) and Figure 11
(in-context tokenization), so a run lines up with the blog's own chunks on identical bytes.
"""

PROBE_TEXTS = {
    "abstract": (
        'Major progress on language models (LMs) in recent years has largely resulted from '
        'moving away from specialized models designed for specific tasks, to general models '
        'based on powerful architectures (e.g. the Transformer) that learn everything from '
        'raw data. Despite this trend, pre-processing steps such as tokenization remain a '
        'barrier to true end-to-end foundation models. We introduce a collection of new '
        'techniques that enable a dynamic chunking mechanism which automatically learns '
        'content- and context- dependent segmentation strategies learned jointly with the '
        'rest of the model. Incorporating this into an explicit hierarchical network (H-Net) '
        'allows replacing the (implicitly hierarchical) tokenization–LM–detokenization '
        'pipeline with a single model learned fully end-to-end. When compute- and data- '
        'matched, an H-Net with one stage of hierarchy operating at the byte level '
        'outperforms a strong Transformer language model operating over BPE tokens. Iterating'
        ' the hierarchy to multiple stages further increases its performance by modeling '
        'multiple levels of abstraction, demonstrating significantly better scaling with data'
        ' and matching the token-based Transformer of twice its size. H-Nets pretrained on '
        'English show significantly increased character-level robustness, and qualitatively '
        'learn meaningful data-dependent chunking strategies without any heuristics or '
        'explicit supervision. Finally, the H-Net’s improvement over tokenized pipelines is '
        'further increased in languages and modalities with weaker tokenization heuristics, '
        'such as Chinese and code, or DNA sequences (nearly 4× improvement in data efficiency'
        ' over baselines), showing the potential of true end-to-end models that learn and '
        'scale better from unprocessed data.'
    ),
    "new_words": (
        'Here is the borvexila. I found a borvexila near the door. The borvexila was blue. I '
        'had never seen a borvexila before. Here is the borvexila. \n'
        '\n'
        'Here is the mipralune. It was a rather small mipralune. I came across the mipralune '
        'near the beach. Here is the mipralune. \n'
        '\n'
        'Here is the velnorith. I saw a velnorith near the house. The velnorith was huge. '
        'There is the velnorith. '
    ),
    "repeated_formats": (
        'The order number that is ready for collection is 1000.\n'
        'The order number that is ready for collection is 1001.\n'
        'The order number that is ready for collection is 1005.\n'
        'The order number that is ready for collection is 1002.\n'
        'The order number that is ready for collection is 1004.\n'
        'The order number that is ready for collection is 1003.\n'
        'The order number that is ready for collection is 1002.\n'
        'The order number that is ready for collection is 1008.\n'
        'The order number that is ready for collection is 1007.\n'
        '\n'
        '\n'
        'GET /archive/download/item100\n'
        'GET /archive/download/item102\n'
        'GET /archive/download/item101\n'
        'GET /archive/download/item107\n'
        'GET /archive/download/item104\n'
        'GET /archive/download/item103\n'
        'GET /archive/download/item102\n'
        'GET /archive/download/item108\n'
        'GET /archive/download/item106\n'
        'GET /archive/download/item109\n'
        'GET /archive/download/item110\n'
        'GET /archive/download/item112\n'
    ),
    "letter_blocks": (
        'LURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURD'
        'LURDLURDLURDLURDLURDLURDLURDLURDLURDLURDLURD\n'
        'End.\n'
        '\n'
        'HYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVWHYVW'
        'HYVWHYVWHYVW\n'
        'End.\n'
        '\n'
        'BFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFYBFY'
        '\n'
        'End.'
    ),
    "digit_blocks": (
        '252635263987352635262526398725263987252639873526252639873526252625263987352635263987'
        '352639872526352635262526398735262526252639873987252625262526352639873526398725263987'
        '252635262526252625263526252639873526398739873526398725262526352625262526398725263526'
        '398735263987398735263987252635262526398725262526352635263987398739872526252635263987'
        '352639873987252625262526252639873526252639872526352625263526252639873526398739873987'
        '252625262526352635263526352625263987252635263987398739873987398725263987252639873987'
        '352625262526352639872526252639873987252639872526398725263987352635263526398735263526'
        '398739873987252635262526252635263526352639873987352635263526252639873526398735263987'
        '398739873987252635262526252635263987398739873987352625263526252635263987398735263987'
        '252635263526352635263987352639872526352639872526398735263526252625263987352639873526'
        '252639873526398739873526'
    ),
}
