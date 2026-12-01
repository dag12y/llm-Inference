import json
import sys
from pathlib import Path

import torch
from vllm import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser

output, *serve_args = sys.argv[1:]
parser = make_arg_parser(FlexibleArgumentParser())
args = parser.parse_args(serve_args)
args.model = args.model_tag
engine = AsyncEngineArgs.from_cli_args(args)
config = engine.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
s = config.scheduler_config
evidence = {
    "argv": serve_args, "gpu": torch.cuda.get_device_name(0), "visible_count": torch.cuda.device_count(),
    "dtype": str(config.model_config.dtype), "max_model_len": config.model_config.max_model_len,
    "max_num_batched_tokens": s.max_num_batched_tokens, "max_num_seqs": s.max_num_seqs,
    "policy": s.policy, "chunked_prefill": s.enable_chunked_prefill,
    "prefix_caching": config.cache_config.enable_prefix_caching,
    "tp": config.parallel_config.tensor_parallel_size, "dp": config.parallel_config.data_parallel_size,
}
Path(output).write_text(json.dumps(evidence, indent=2) + "\n")
