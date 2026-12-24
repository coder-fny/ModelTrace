"""Build a single scheduler step using native vLLM KV allocation."""


def schedule_batch(cfg, cache, args):
    from vllm import SamplingParams
    from vllm.v1.request import Request
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config, resolve_kv_cache_block_sizes
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    register_all_kvcache_specs(cfg)
    scheduler_cache = generate_scheduler_kv_cache_config([cache])
    sizes = resolve_kv_cache_block_sizes(scheduler_cache, cfg)
    caching = cfg.cache_config.enable_prefix_caching
    hasher = None
    if caching:
        from vllm.utils.hashing import get_hash_fn_by_name
        from vllm.v1.core.kv_cache_utils import init_none_hash, get_request_block_hasher
        hash_fn = get_hash_fn_by_name(cfg.cache_config.prefix_caching_hash_algo)
        init_none_hash(hash_fn)
        hasher = get_request_block_hasher(sizes[1], hash_fn, cfg.num_hash_lookahead_tokens)
    manager = KVCacheManager(scheduler_cache, cfg.model_config.max_model_len,
                             *sizes, enable_caching=caching, dcp_world_size=args.parallel.cp)
    context = args.context
    step = SchedulerOutput.make_empty()
    step.finished_req_ids.update(getattr(args, "finished_requests", ()))
    for i in range(args.tokens):
        prompt = [i] * (args.query_len if args.phase == "prefill" else max(1, context))
        req = Request(getattr(args, "request_prefix", "") + str(i), prompt, SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher)
        if manager.allocate_slots(req, context + args.query_len) is None:
            raise RuntimeError("Insufficient native KV blocks for this scenario")
        req.num_computed_tokens = context
        blocks = manager.get_block_ids(req.request_id)
        step.scheduled_new_reqs.append(NewRequestData.from_request(req, blocks, prompt))
        step.num_scheduled_tokens[req.request_id] = args.query_len
    step.total_num_scheduled_tokens = args.scheduled
    return step
