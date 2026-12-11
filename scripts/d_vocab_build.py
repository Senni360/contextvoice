"""Build the public developer lexicon (``data/lexicon/dev_terms.jsonl``).

Authored source lines live in ``data/lexicon/parts/*.src`` as tab-separated records::

    term<TAB>category<TAB>spoken|spoken<TAB>misheard|misheard

Fields after ``category`` may be left empty.  When ``spoken`` is empty it is derived from
the written form (camelCase/snake_case splitting, spelled-out acronyms, dotted file names).
When ``misheard`` is empty it is derived from the spoken form with a hand-written
acoustic-confusion table.  Every derived mishearing is a sound-alike (homophone, word
split, or common-word substitution) - never a typo.  A term whose sound is unambiguous
simply gets no misheard forms.

Usage::

    python scripts/d_vocab_build.py            # writes data/lexicon/dev_terms.jsonl
"""

from __future__ import annotations

import json
import re
from collections import Counter, OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PARTS_DIR = REPO / "data" / "lexicon" / "parts"
OUT_PATH = REPO / "data" / "lexicon" / "dev_terms.jsonl"

# --------------------------------------------------------------------------------------
# Acoustic confusion tables (hand-written; sound-alikes, not typos)
# --------------------------------------------------------------------------------------

# Well-known pronunciations that are not derivable from spelling alone.
PRONUNCIATION = {
    "json": ["jason"],
    "jsonp": ["jason p"],
    "sql": ["sequel"],
    "mysql": ["my sequel"],
    "postgres": ["post gress"],
    "postgresql": ["post gress q l"],
    "sqlite": ["sequel lite", "sequel light"],
    "nginx": ["engine x"],
    "kubectl": ["kube control", "kube cuddle"],
    "kubernetes": ["koobernetes"],
    "gif": ["jif"],
    "ascii": ["as key"],
    "gui": ["gooey"],
    "sudo": ["pseudo"],
    "gnu": ["guh new", "new"],
    "regex": ["redgex"],
    "regexp": ["redgex p"],
    "sequelize": ["sequel eyes"],
    "crontab": ["cron tab"],
    "iptables": ["i p tables"],
    "wget": ["w get", "double u get"],
    "curl": ["kurl"],
    "scp": ["s c p", "secure copy"],
    "kafka": ["kaf ka"],
    "grafana": ["gra fana"],
    "prometheus": ["pro metheus"],
    "grafanaql": ["gra fan a q l"],
    "vmware": ["v m ware"],
    "xcode": ["x code"],
    "yaml": ["yam el"],
    "toml": ["tom el"],
    "env": ["en v"],
    "dotenv": ["dot envy"],
    "oauth": ["oh auth"],
    "async": ["a sink"],
    "await": ["a wait"],
    "eslint": ["e s lint"],
    "k8s": ["kates", "k eight s"],
    "s3": ["s three"],
    "ec2": ["e c two"],
    "iam": ["i am"],
    "rustc": ["rust c"],
    "golang": ["go lang"],
    "goroutine": ["go routine"],
    "npm": ["n p m"],
    "pnpm": ["p n p m"],
    "tsx": ["t s x"],
    "jsx": ["j s x"],
    "llm": ["l l m"],
    "vllm": ["v l l m"],
    "rag": ["rack"],
    "lora": ["laura"],
    "mcp": ["m c p"],
    "gpt": ["g p t"],
    "mv": ["move"],
    "rm": ["remove", "arm"],
    "cd": ["see d", "see dee"],
    "ls": ["list", "l s"],
    "ps": ["p s", "processes"],
    "grep": ["grep", "gripp"],
    "awk": ["awk", "orc"],
    "sed": ["said", "s e d"],
    "tar": ["tar", "tarball"],
    "chmod": ["ch mod", "sh mod"],
    "chown": ["ch own", "sh own"],
    "ssh": ["s s h"],
    "tty": ["t t y"],
    "etc": ["et cetera", "e t c"],
    "usr": ["user"],
    "tmp": ["temp"],
    "dev": ["dev", "death"],
    "lib": ["lib", "libe"],
    "bin": ["bin", "been"],
    "uuid": ["u u i d"],
    "jwt": ["j w t"],
    "yarn": ["yearn"],
    "jest": ["just"],
    "vite": ["veet"],
    "gpu": ["g p u"],
    "cpu": ["c p u"],
    "utc": ["u t c"],
    "iso": ["i s o"],
    "uri": ["u r i", "you are i"],
    "url": ["u r l", "earl"],
    "arg": ["arg", "args"],
    "kube": ["cube"],
}

# Word -> plausible ASR substitutions.  Every value is a sound-alike of the key.
WORD_CONF = {
    # language / general programming vocabulary
    "state": ["stayed", "status"],
    "status": ["state us", "stayed us"],
    "hook": ["huck", "hood"],
    "hooks": ["hucks", "hoods"],
    "props": ["prop", "praps"],
    "prop": ["props", "prap"],
    "render": ["rendered", "renter"],
    "effect": ["affect", "a fact"],
    "use": ["you's", "youths"],
    "used": ["use to", "you's to"],
    "user": ["usher", "you sir"],
    "node": ["note"],
    "note": ["node"],
    "route": ["root", "rout"],
    "routes": ["roots", "routs"],
    "router": ["rooter", "rowter"],
    "root": ["route"],
    "cache": ["cash", "catch"],
    "cached": ["cashed", "catched"],
    "queue": ["cue", "q"],
    "queues": ["cues", "q's"],
    "get": ["git", "gut"],
    "git": ["get"],
    "main": ["mane", "maine"],
    "domain": ["the main", "doe main"],
    "sync": ["sink", "cinque"],
    "sink": ["sync"],
    "async": ["a sink"],
    "await": ["a wait", "a weight"],
    "wait": ["weight", "white"],
    "awaiting": ["a waiting"],
    "byte": ["bite", "bight"],
    "bytes": ["bites", "bights"],
    "bit": ["bet"],
    "class": ["clash", "klaus"],
    "component": ["complement"],
    "components": ["complements"],
    "context": ["con text", "contact"],
    "array": ["a ray", "arrow"],
    "arrow": ["a row", "array"],
    "boolean": ["bullion", "booleans"],
    "string": ["sting"],
    "strings": ["stings"],
    "integer": ["int jur"],
    "float": ["flote", "flawed"],
    "double": ["dubble"],
    "lambda": ["lamb duh", "lam the"],
    "tuple": ["two pole", "tupel"],
    "dict": ["dickt"],
    "dictionary": ["dick shun airy"],
    "list": ["least"],
    "set": ["said"],
    "loop": ["loupe"],
    "loops": ["loupes"],
    "thread": ["tread", "threat"],
    "threads": ["treads", "threats"],
    "flag": ["flak"],
    "flags": ["flaks"],
    "scope": ["scoop"],
    "scope'd": ["scooped"],
    "token": ["toe can", "toking"],
    "tokens": ["toe cans"],
    "prompt": ["prom", "promped"],
    "prompts": ["proms"],
    "model": ["modal"],
    "models": ["modals"],
    "agent": ["a gent"],
    "agents": ["a gents"],
    "server": ["saver"],
    "servers": ["savers"],
    "client": ["clint"],
    "clients": ["clints"],
    "commit": ["come it"],
    "commit": ["come it", "committed"],
    "branch": ["brunch"],
    "branches": ["brunches"],
    "merge": ["marge"],
    "merged": ["marge'd"],
    "push": ["bush"],
    "pulled": ["pooled"],
    "clone": ["clown"],
    "cloned": ["clowned"],
    "fork": ["folk"],
    "forks": ["folks"],
    "repo": ["reppo"],
    "repos": ["reppos"],
    "type": ["tape"],
    "typed": ["taped"],
    "types": ["tapes"],
    "value": ["val you"],
    "values": ["val yous"],
    "field": ["filled"],
    "fields": ["filleds"],
    "index": ["in dex"],
    "indexes": ["in dexs"],
    "query": ["quarry"],
    "queries": ["quarries"],
    "build": ["billed"],
    "builds": ["bills"],
    "debug": ["the bug", "de bug"],
    "debugger": ["de bugger"],
    "log": ["lock"],
    "logs": ["locks"],
    "read": ["red"],
    "reads": ["reds"],
    "write": ["right", "rite"],
    "writer": ["righter"],
    "link": ["lynx"],
    "links": ["lynxes"],
    "call": ["coal"],
    "calls": ["coals"],
    "back": ["bag"],
    "front": ["frond"],
    "end": ["and"],
    "start": ["stat"],
    "started": ["statted"],
    "stop": ["stock"],
    "run": ["won"],
    "runs": ["ones"],
    "test": ["text"],
    "tests": ["texts"],
    "testing": ["texting"],
    "mock": ["muck"],
    "mocks": ["mucks"],
    "fake": ["fate"],
    "lint": ["lent"],
    "formatted": ["for matted"],
    "parser": ["parcer"],
    "parse": ["pars"],
    "schema": ["skee ma"],
    "schemas": ["skee mas"],
    "payload": ["pay load"],
    "request": ["re quest"],
    "requests": ["re quests"],
    "response": ["re sponse"],
    "header": ["head er"],
    "headers": ["head ers"],
    "cookie": ["kooky"],
    "cookies": ["kookys"],
    "session": ["sessions", "shun"],
    "auth": ["oath", "awe th"],
    "author": ["auther"],
    "azure": ["as you're"],
    "sure": ["shore"],
    # infra / devops
    "docker": ["docker", "dok er"],
    "image": ["image", "im a ge"],
    "volume": ["volumes"],
    "namespace": ["name space"],
    "deploy": ["de ploy"],
    "deployed": ["de ployed"],
    "deployment": ["de ploy mint"],
    "cluster": ["cluster"],
    "pod": ["pot"],
    "pods": ["pots"],
    "helm": ["hell m"],
    "node_modules": ["node modules"],
    "terraform": ["terra form"],
    "ansible": ["ansi bull"],
    "jenkins": ["jenkins", "jen kins"],
    "pipeline": ["pipe line"],
    "ingress": ["in gress"],
    "egress": ["e gress"],
    "load balancer": ["load balance her"],
    "virtual": ["virt ual"],
    "machine": ["machin"],
    "bucket": ["buck it"],
    "instance": ["in stance"],
    "region": ["reagion"],
    "snapshot": ["snap shot"],
    "throttle": ["throttel"],
    "telemetry": ["tell em a tree"],
    "latency": ["latesy"],
    "throughput": ["threw put"],
    "through": ["threw"],
    "proxy": ["proxy", "proxies"],
    "jitter": ["jidd er"],
    "quota": ["quoter"],
    "tenant": ["tenet"],
    "gateway": ["gate way"],
    "firewall": ["fire wall"],
    "subnet": ["sub net"],
    "route table": ["root table"],
    "autoscaler": ["auto scaler"],
    "kubernetes": ["koobernetes"],
    "container": ["con tainer"],
    "containers": ["con tainers"],
    "registry": ["reg i stree"],
    "manifest": ["man i fest"],
    "artifact": ["artifact", "artefact"],
    "webhook": ["web hook"],
    "webhooks": ["web hooks"],
    "workflow": ["work flow"],
    "workflows": ["work flows"],
    "cron": ["krone"],
    "cronjob": ["cron job"],
    "virtual machine": ["virtual machin"],
    # python / data
    "python": ["pie thon"],
    "pandas": ["pandas", "pan das"],
    "numpy": ["num pie"],
    "django": ["jango", "dee jango"],
    "flask": ["flask", "floss k"],
    "fastapi": ["fast a p i", "fast appy"],
    "pytest": ["pie test"],
    "pydantic": ["pie dantic"],
    "argparse": ["arg parse"],
    "dataclass": ["data class"],
    "asyncio": ["a sink io", "async io"],
    "numpy array": ["num pie a ray"],
    "dataframe": ["data frame"],
    "series": ["serious"],
    "sklearn": ["s k learn"],
    "matplotlib": ["mat plot lib"],
    "seaborn": ["sea born"],
    "keras": ["care as"],
    "pytorch": ["py torch", "pie torch"],
    "tensorflow": ["tensor flow"],
    "transformers": ["transform errs"],
    "huggingface": ["hugging face"],
    "dataclass field": ["data class filled"],
    "pickle": ["picket"],
    "venv": ["vee env"],
    "conda": ["con duh"],
    "jupyter": ["jupiter"],
    "notebook": ["note book"],
    "colab": ["co lab"],
    "numpy axis": ["num pie axes"],
    "raster": ["rasper"],
    "vector": ["victor"],
    "embedding": ["in bedding"],
    "embeddings": ["in beddings"],
    "tokenizer": ["toe can riser"],
    "checkpoint": ["check point"],
    "quantize": ["quant eyes"],
    "quantized": ["quant eyesd"],
    "sampling": ["sample ing"],
    "inference": ["in ference"],
    "benchmark": ["bench mark"],
    "dataset": ["data set"],
    "datasets": ["data sets"],
    "corpus": ["corpse"],
    "annotation": ["an a tation"],
    "annotation": ["an o tation"],
    # rust / go
    "cargo": ["car go"],
    "rust": ["rest"],
    "rustup": ["rust up"],
    "crate": ["crayt"],
    "crates": ["crayts"],
    "traits": ["trays"],
    "trait": ["tray"],
    "borrow": ["borrough"],
    "closure": ["closer"],
    "goroutine": ["go routine"],
    "nil": ["nill"],
    "panic": ["pannec"],
    "defer": ["defur"],
    "chan": ["chon"],
    "gofmt": ["go format"],
    "gopath": ["go path"],
    "mux": ["mucks"],
    # js/ts
    "webpack": ["web pack"],
    "esbuild": ["e s build"],
    "rollup": ["roll up"],
    "eslint": ["e s lint", "is lint"],
    "prettier": ["pretty er"],
    "babel": ["babble"],
    "tsconfig": ["t s config"],
    "vitest": ["vee test", "vite test"],
    "cypress": ["sip press"],
    "playwright": ["play right"],
    "selenium": ["sa lenium"],
    "storybook": ["story book"],
    "remix": ["re mix"],
    "svelte": ["svelt"],
    "sveltekit": ["svelte kit"],
    "nuxt": ["nux"],
    "vue": ["view", "vew"],
    "angular": ["angle ar"],
    "thunk": ["thunk", "tunk"],
    "saga": ["saw ga"],
    "zustand": ["zoo stand"],
    "redux": ["re ducks", "re ducts"],
    "tanstack": ["tan stack"],
    "mobx": ["mob x"],
    "axios": ["axe ee os", "oxios"],
    "fetch": ["fitch"],
    "swr": ["s w r"],
    "zod": ["zod", "sod"],
    "prisma": ["prizma"],
    "drizzle": ["drizz el"],
    "kysely": ["kiss lee"],
    "sequelize": ["sequel eyes"],
    "supabase": ["super base"],
    "firebase": ["fire base"],
    "vercel": ["versel"],
    "netlify": ["net li fy"],
    "traefik": ["traffic"],
    "varnish": ["varnish", "varnish"],
    "swagger": ["swag er"],
    "postman": ["post man"],
    "insomnia": ["in somnia"],
    "yup": ["yup", "yep"],
    "jotai": ["joe tie"],
    "recoil": ["re coil"],
    "nanoid": ["nano id"],
    "lodash": ["low dash"],
    "underscore": ["under score"],
    "moment": ["moment", "momentum"],
    "dayjs": ["day j s"],
    "chartjs": ["chart j s"],
    "threejs": ["three j s"],
    "d3js": ["d three j s"],
    "gsap": ["g snap"],
    "tailwind": ["tail wind"],
    "bootstrap": ["boot strap"],
    "chakra": ["shock ra"],
    "radix": ["ray dix"],
    "shadcn": ["shad see n"],
    "emotion": ["e motion"],
    # testing / tooling
    "junit": ["jay unit"],
    "selenium grid": ["sa lenium grid"],
    "k6": ["k six", "kay six"],
    "locust": ["low cust"],
    "gatling": ["gat ling"],
    "sonarqube": ["sonar cube"],
    "jest snapshot": ["just snap shot"],
    "coverage": ["cover age"],
    "fixture": ["fix ture"],
    "fixtures": ["fix tures"],
    "parametrize": ["pa ram a trize"],
    "regression": ["re gression"],
    "flaky": ["flak ey"],
    "assert": ["a sert"],
    "assertion": ["a sertion"],
    # web / http
    "http": ["h t t p"],
    "https": ["h t t p s"],
    "api": ["a p i", "appy"],
    "rest": ["wrest"],
    "graphql": ["graph q l", "graph cool"],
    "grpc": ["g r p c", "gee are pee see"],
    "websocket": ["web socket"],
    "bearer": ["bear er"],
    "cors": ["cores", "cors"],
    "csrf": ["c s r f"],
    "xss": ["x s s"],
    "dns": ["d n s"],
    "cdn": ["c d n"],
    "tls": ["t l s"],
    "ssl": ["s s l"],
    "port": ["porch"],
    "host": ["hostess"],
    "endpoint": ["end point"],
    "middleware": ["middle ware"],
    "controller": ["control er"],
    "service": ["servus"],
    "services": ["servuses"],
    "resource": ["ree source"],
    "resources": ["ree sources"],
    "mutation": ["you tation"],
    "mutation": ["mu tation"],
    "resolver": ["re solver"],
    "serialize": ["cereal ize"],
    "serializer": ["cereal iser"],
    "deserialize": ["de cereal ize"],
    "pagination": ["page in ation"],
    "pagination": ["padge in ation"],
    "idempotent": ["idem potent"],
    "idempotency": ["idem potency"],
    "throttling": ["thrott ling"],
    "retry": ["re try"],
    "backoff": ["back off"],
    "rate limit": ["rate limmet"],
    "oauth flow": ["oh auth flow"],
    "jwt token": ["j w t toe can"],
    "cookie jar": ["kooky jar"],
    # file / misc
    "package": ["pack age"],
    "json": ["jason"],
    "yaml": ["yam el"],
    "toml": ["tom el"],
    "markdown": ["mark down"],
    "readme": ["read me"],
    "makefile": ["make file"],
    "dockerfile": ["docker file"],
    "gitignore": ["git ignore"],
    "lockfile": ["lock file"],
    "dotfile": ["dot file"],
    "changelog": ["change log"],
    "guideline": ["guide line"],
    "worktree": ["work tree"],
    "gitignore file": ["git ignore file"],
    "camelcase": ["camel case"],
    "snake_case": ["snake case"],
    "kebab": ["kabob"],
    "license": ["licence"],
    "deprecated": ["depricated"],
    "deprecation": ["deprication"],
    "migrate": ["my grate"],
    "migration": ["my gration"],
    "migrations": ["my grations"],
    "seeding": ["seeding", "see ding"],
    "rollback": ["roll back"],
    "rollout": ["roll out"],
    "hotfix": ["hot fix"],
    "backlog": ["back log"],
    "standup": ["stand up"],
    "sprint": ["sprint", "sprinted"],
    "epic": ["ep ik"],
    "ticket": ["tick it"],
    "blocker": ["block er"],
    "onboarding": ["on boarding"],
    "scaffold": ["scaff old"],
    "monorepo": ["mono reppo"],
    "workspace": ["work space"],
    "toolchain": ["tool chain"],
    "runtime": ["run time"],
    "compiler": ["compiler", "come piler"],
    "interpreter": ["in terpreter"],
    "syntax": ["sin tax"],
    "semantics": ["semantix"],
    "recursion": ["re cursion"],
    "iteration": ["it eration"],
    "iterator": ["it erator"],
    "generator": ["gen erator"],
    "decorator": ["deco rator"],
    "inheritance": ["in heritance"],
    "polymorphism": ["poly morphism"],
    "abstraction": ["abs traction"],
    "encapsulation": ["in capsule ation"],
    "immutable": ["im mute able"],
    "mutable": ["mute able"],
    "nullable": ["null able"],
    "optional": ["op shun al"],
    "generic": ["gen eric"],
    "generics": ["gen erics"],
    "callback": ["call back"],
    "callbacks": ["call backs"],
    "listener": ["listener", "list en er"],
    "handler": ["hand ler"],
    "handlers": ["hand lers"],
    "watcher": ["watch er"],
    "scheduler": ["skeduler"],
    "dispatcher": ["dispatch er"],
    "reducer": ["re dooser", "re ducer"],
    "selector": ["select er"],
    "observable": ["observ able"],
    "subscription": ["sub scription"],
    "subscriptions": ["sub scriptions"],
    "buffer": ["buffer", "buff er"],
    "buffers": ["buff ers"],
    "stream": ["stream", "streem"],
    "streams": ["streems"],
    "chunk": ["chunk", "chonk"],
    "chunks": ["chonks"],
    "batch": ["batch", "batch"],
    "batches": ["batches"],
    "worker": ["work er"],
    "workers": ["work ers"],
    "queue worker": ["cue work er"],
    "deadlock": ["dead lock"],
    "race condition": ["race condition", "raise condition"],
    "memory leak": ["memory leek"],
    "stack trace": ["stack trace", "stack trays"],
    "traceback": ["trace back"],
    "exception": ["ex ception"],
    "error": ["air or"],
    "warning": ["warn ing"],
    "fatal": ["fay tal"],
    "segfault": ["seg fault"],
    "pointer": ["poynter"],
    "reference": ["refer ence"],
    "allocation": ["al o cation"],
    "garbage collector": ["garbage collect er"],
    "heap": ["heep"],
    "stack": ["stak"],
    "kernel": ["colonel"],
    "process": ["pro cess"],
    "processes": ["pro cesses"],
    "daemon": ["demon"],
    "socket": ["sock it"],
    "sockets": ["sock its"],
    "packet": ["pack it"],
    "packets": ["pack its"],
    "serial port": ["cereal port"],
    "baud": ["bawd"],
    "timestamp": ["time stamp"],
    "timezone": ["time zone"],
    "epoch": ["epic"],
    "parsing date": ["parcing date"],
    "cron schedule": ["krone schedule"],
    "format string": ["for mat string"],
    "webhook secret": ["web hook secret"],
    "rotation": ["row tation"],
    "encryption": ["in cry ption"],
    "decrypt": ["de crypt"],
    "hash": ["hashed"],
    "salt": ["salted"],
    "digest": ["die jest"],
    "checksum": ["check sum"],
    "base64": ["base sixty four"],
    "hex": ["hecks"],
    "uuid v4": ["u u i d v four"],
    "nonce": ["nons"],
    "keystore": ["key store"],
    "certificate": ["sir tificate"],
    "authority": ["a uthority"],
    "revoke": ["re voke"],
    "scope token": ["scoop toe can"],
    "permission": ["per mission"],
    "role": ["roll"],
    "policy": ["polly see"],
    "guardrail": ["guard rail"],
    "sandbox": ["sand box"],
    "staging": ["staid ging"],
    "production": ["prod"],
    "preview": ["pre view"],
    "rollout strategy": ["roll out strategy"],
    "canary": ["canary", "kanary"],
    "blue green": ["blue green"],
    "feature flag": ["feature flak"],
    "sentiment": ["sent iment"],
    "language model": ["language modal"],
    "large language model": ["large language modal"],
    "prompt engineering": ["prom engineering"],
    "fine tuning": ["fine tuning", "fine tune ing"],
    "reinforcement": ["re in force ment"],
    "hallucination": ["hal oo sin ation"],
    "hallucinations": ["hal oo sin ations"],
    "temperature": ["temper ature"],
    "top p": ["top pee"],
    "context window": ["con text window"],
    "system prompt": ["system prom"],
    "few shot": ["few shot", "fue shot"],
    "zero shot": ["zero shot"],
    "chain of thought": ["chain of thought", "chain a thought"],
    "grounding": ["ground ing"],
    "guardrails": ["guard rails"],
    "multimodal": ["multi modal"],
    "modality": ["modal ity"],
    "latent": ["lay tent"],
    "attention": ["at tension"],
    "transformer": ["trans former"],
    "diffusion": ["dif fusion"],
    "distillation": ["dis till ation"],
    "quantization": ["quant eye zation"],
    "pruning": ["prune ing"],
    "sparse": ["spars"],
    "dense": ["dense", "dents"],
    "throughput tokens": ["threw put toe cans"],
    "time to first token": ["time to first toe can"],
    "streaming": ["stream ing"],
    "batch inference": ["batch in ference"],
}

# Extra tokens that recur across package/library names.
WORD_CONF.update(
    {
        "kit": ["kid"],
        "cli": ["cly", "see el eye"],
        "ui": ["you eye", "we"],
        "db": ["dee bee"],
        "app": ["ep"],
        "core": ["corps", "coal"],
        "utils": ["you tils", "you till's"],
        "tools": ["tules"],
        "docs": ["docks"],
        "ops": ["opps"],
        "sdk": ["ess dee kay"],
        "sso": ["ess ess oh"],
        "api's": ["appy's"],
        "scheduler": ["skeduler"],
        "sdk's": ["ess dee kay's"],
        "gen": ["jen"],
        "init": ["in it"],
        "lib": ["lib"],
        "pkg": ["package"],
        "repo's": ["reppo's"],
        "schema's": ["skee ma's"],
        "staging": ["staid ging"],
        "prod": ["prodd"],
        "helmet": ["hell met"],
        "express": ["ex press"],
        "router": ["rooter"],
        "rooter": ["router"],
        "oss": ["oh ess ess"],
        "foss": ["foss"],
        "vec": ["vek"],
        "mat": ["matt"],
        "net": ["nett"],
        "zip": ["zep"],
        "ssl": ["ess ess el"],
        "tls": ["tee el ess"],
        "kv": ["kay vee"],
        "py": ["pie"],
        "js": ["j s"],
        "ts": ["t s"],
        "go": ["go"],
        "rs": ["are ess"],
        "php": ["pee aitch pee"],
        "yml": ["yam el"],
        "toml": ["tom el"],
        "ini": ["iny"],
        "cfg": ["config"],
        "dir": ["dear"],
        "tmp": ["temp"],
        "pkg": ["pack age"],
        "req": ["wreck"],
        "res": ["rez"],
        "src": ["source"],
        "bin": ["been"],
        "cmd": ["command"],
        "exe": ["ex ee"],
        "dll": ["dee el el"],
        "jar": ["jar"],
        "bat": ["bad"],
        "ps1": ["p s one"],
        "sh": ["shell"],
        "bash": ["bash"],
        "zsh": ["z shell"],
        "md": ["em dee"],
        "rst": ["rest"],
        "pdf": ["pee dee eff"],
        "png": ["ping"],
        "jpg": ["jay peg"],
        "gif": ["jif"],
        "svg": ["s v g"],
        "ico": ["eye co"],
        "woff": ["woff"],
        "ttf": ["tee tee eff"],
        "wav": ["wave"],
        "mp3": ["em pee three"],
        "mp4": ["em pee four"],
        "csv": ["see ess vee"],
        "parquet": ["par kay"],
        "arrow": ["a row"],
        "orc": ["orc"],
        "grpc": ["gee are pee see"],
        "aws": ["awes"],
        "gcp": ["gee see pee"],
        "ecs": ["each see ess"],
        "sdk": ["ess dee kay"],
        "cli tool": ["cly tool"],
        "chart": ["chard"],
        "spark": ["sparc"],
        "flink": ["f link"],
        "beam": ["beem"],
        "hive": ["high v"],
        "hbase": ["aitch base"],
        "impala": ["im pala"],
        "presto": ["presto"],
        "trino": ["treeno"],
        "kylin": ["ky lin"],
        "superset": ["super set"],
        "metabase": ["meta base"],
        "looker": ["look er"],
        "tableau": ["tab low"],
        "power bi": ["power bye"],
        "qlik": ["click"],
        "dbt": ["dee bee tee"],
        "dagster": ["dag ster"],
        "airbyte": ["air bite"],
        "fivetran": ["five tran"],
        "segment": ["seg mint"],
        "snowplow": ["snow plow"],
        "rudderstack": ["rudder stack"],
        "singer": ["sing er"],
        "mlflow": ["m l flow"],
        "kubeflow": ["kube flow"],
        "airflow": ["air flow"],
        "ray": ["ray"],
        "spark job": ["sparc job"],
        "notebooks": ["note books"],
        "features": ["feature's"],
        "labels": ["label's"],
        "training set": ["training set"],
        "validation set": ["validation set"],
        "test set": ["text set"],
        "holdout": ["hold out"],
        "cross validation": ["cross validation"],
        "overfitting": ["over fitting"],
        "underfitting": ["under fitting"],
        "regularization": ["regular eye zation"],
        "gradient": ["gray dee ent"],
        "learning rate": ["learning rate"],
        "epochs": ["e pocks"],
        "batch size": ["batch size"],
        "loss function": ["loss function"],
        "accuracy": ["ax you racy"],
        "precision": ["pre cision"],
        "recall": ["re call"],
        "f1 score": ["f one score"],
        "confusion matrix": ["con fusion matrix"],
        "roc auc": ["rock aw c"],
        "silhouette": ["sil you ette"],
        "perplexity": ["per plexity"],
        "bleu": ["blue"],
        "rouge": ["rooge"],
        "wer": ["word error rate"],
        "cer": ["see ee are"],
    }
)

# Whole spoken phrases that confuse in a way word substitution cannot express.
PHRASE_CONF = {
    "use state": ["you state", "use stayed", "used state"],
    "use effect": ["you effect", "use the fact", "you a fact"],
    "use context": ["you context", "use con text"],
    "use reducer": ["you reducer", "use re dooser"],
    "use ref": ["you ref", "use rough"],
    "use memo": ["you memo", "use memory"],
    "use callback": ["you callback", "use call back"],
    "use layout effect": ["you layout effect", "use layout affect"],
    "use state hook": ["you state hook", "use stayed hook"],
    "next js": ["next jazz", "next j s"],
    "nest js": ["nest jazz", "next jazz"],
    "nuxt js": ["nuxt jazz"],
    "vue js": ["view jazz", "view j s"],
    "node js": ["node jazz", "node j s"],
    "three js": ["three jazz"],
    "d three js": ["d3 j s", "dee three jazz"],
    "tailwind css": ["tailwind c s s", "tail wind c s s"],
    "react dom": ["react dumb", "react domme"],
    "react native": ["react nativity", "react nativ"],
    "auth provider": ["oth provider", "auth provid er"],
    "package json": ["package jason", "pack age jason"],
    "ts config": ["t s config", "tsconf ig"],
    "t s config": ["ts config", "t this config"],
    "t s x": ["t s ex", "tsx"],
    "j s x": ["j s ex", "jsx"],
    "dot env": ["dot envy", "dote env"],
    "dot git ignore": ["dot git ignore", "dot get ignore"],
    "git hub": ["git hub", "get hub"],
    "git lab": ["get lab", "git lab"],
    "git flow": ["git flow", "get flow"],
    "pull request": ["pool request", "pull re quest"],
    "merge request": ["marge request", "merge re quest"],
    "pull request review": ["pool request review"],
    "stack overflow": ["stack overflo", "stack over flow"],
    "kube control": ["cube control", "kube controll"],
    "kube cuddle": ["cube cuddle"],
    "engine x": ["en gin x", "n gin x"],
    "source control": ["sauce control"],
    "access token": ["axis token", "excess toe can"],
    "api key": ["a p i key", "appy key"],
    "secret key": ["secrete key"],
    "public key": ["public quay"],
    "private key": ["private quay"],
    "command line": ["command lion"],
    "command prompt": ["command prom"],
    "working directory": ["working directory", "work in directory"],
    "file system": ["file sistem"],
    "operating system": ["operation system"],
    "environment variable": ["in vironment variable"],
    "null pointer": ["null poynter"],
    "seg fault": ["segfault", "seg fall"],
    "stack trace": ["stack trayce"],
    "race condition": ["raise condition"],
    "memory leak": ["memory leek", "memory leek"],
    "unit test": ["you knit text", "unit text"],
    "integration test": ["integration text"],
    "end to end": ["end to end", "n to n"],
    "code review": ["code revue"],
    "code base": ["code bass"],
    "type error": ["type air or"],
    "null safety": ["null safe tea"],
    "edge case": ["edge case", "edged case"],
    "happy path": ["happy pass"],
    "break point": ["breakpoint", "brake point"],
    "single sign on": ["single sign on", "single sign on"],
    "sign in": ["sign in", "sine in"],
    "log in": ["login", "loggin"],
    "rate limiting": ["rate limiting", "rate limmeting"],
    "load balancer": ["load balance er", "lode balancer"],
    "virtual machine": ["virtual machin", "virtual mission"],
    "object storage": ["object storage", "object storridge"],
    "message queue": ["message cue", "message q"],
    "event bus": ["event buss"],
    "event driven": ["event drivven"],
    "pub sub": ["pub sub", "pubs ub"],
    "dead letter queue": ["dead letter cue"],
    "back pressure": ["back pressure", "back presha"],
    "circuit breaker": ["circuit break er"],
    "service mesh": ["service mesh", "service mess"],
    "side car": ["sidecar", "side car"],
    "control plane": ["control plain"],
    "data plane": ["data plain"],
    "zero downtime": ["zero down time"],
    "high availability": ["high avail ability"],
    "disaster recovery": ["disaster recovery", "disaster recoveree"],
    "fault tolerance": ["fault tolerance", "fault tolerant"],
    "identity and access management": ["i am"],
}


def _split_ident(term: str) -> list[str]:
    """Split a written term into spoken tokens (camelCase, snake_case, dots, slashes)."""
    text = term
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    text = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", text)
    text = re.sub(r"(?<=[0-9])(?=[A-Za-z])", " ", text)
    text = text.replace("@", " at ")
    text = text.replace(".", " dot ")
    text = re.sub(r"[_/\\-]+", " ", text)
    text = text.replace(":", " ")
    return [word for word in text.split() if word]


def _spoken_variants(term: str) -> list[str]:
    tokens = _split_ident(term)
    if not tokens:
        return []
    spelled: list[str] = []
    plain: list[str] = []
    for token in tokens:
        stripped = token.strip(".")
        if stripped and stripped.isupper() and len(stripped) >= 2:
            spelled.append(" ".join(stripped.lower()))
            plain.append(stripped.lower())
        else:
            lowered = token.lower()
            spelled.append(lowered)
            plain.append(lowered)
    variants: list[str] = [" ".join(spelled)]
    plain_form = " ".join(plain)
    if plain_form != variants[0]:
        variants.append(plain_form)
    lower = term.lower()
    if lower in PRONUNCIATION:
        variants.extend(PRONUNCIATION[lower])
    if not re.search(r"[._/\\@-]", term):
        joined = re.sub(r"\s+", "", lower)
        if joined and joined not in variants:
            variants.append(joined)
    seen: OrderedDict[str, None] = OrderedDict()
    for variant in variants:
        cleaned = " ".join(variant.split())
        if cleaned and cleaned not in seen:
            seen[cleaned] = None
    return list(seen)


def _misheard_from_spoken(spoken: str, limit: int = 4) -> list[str]:
    phrase = " ".join(spoken.split())
    found: list[str] = []

    def add(candidate: str) -> None:
        candidate = " ".join(candidate.split())
        if candidate and candidate != phrase and candidate not in found:
            found.append(candidate)

    for candidate in PHRASE_CONF.get(phrase, []):
        add(candidate)

    tokens = phrase.split()
    for index, token in enumerate(tokens):
        for replacement in WORD_CONF.get(token, []):
            add(" ".join(tokens[:index] + [replacement] + tokens[index + 1 :]))
        if len(found) >= limit:
            break

    # Productive reduction rules that ASR really does produce on unfamiliar words.
    if len(found) < limit:
        if tokens[-1].endswith("ing") and len(tokens[-1]) > 5:
            add(" ".join(tokens[:-1] + [tokens[-1][:-3] + "in"]))
        if tokens[-1].endswith("tion") and len(tokens[-1]) > 6:
            add(" ".join(tokens[:-1] + [tokens[-1][:-4] + "shun"]))
        if tokens[-1].endswith("ies") and len(found) < limit:
            add(" ".join(tokens[:-1] + [tokens[-1][:-3] + "ees"]))
        # A joined spelling of a split name is a normal ASR segmentation choice.
        if len(tokens) > 1 and "".join(tokens) not in tokens:
            add("".join(tokens))
    # Last resort for out-of-vocabulary names: a same-sound respelling of the longest token.
    if not found:
        longest = max(tokens, key=len)
        respelled = (
            longest.replace("ck", "k")
            .replace("ph", "f")
            .replace("qu", "kw")
            .replace("c", "k")
            .replace("x", "ks")
        )
        if respelled != longest and len(longest) >= 5:
            add(" ".join(tokens[: tokens.index(longest)] + [respelled] + tokens[tokens.index(longest) + 1 :]))

    if len(tokens) >= 2 and not found:
        # Adjacent-word split of the first token, e.g. "grafana" style names.
        first = tokens[0]
        if len(first) >= 6:
            add(" ".join([first[: len(first) // 2], first[len(first) // 2 :]] + tokens[1:]))
    return found[:limit]


def _clean_forms(values: list[str], term: str | None = None) -> list[str]:
    """Trim whitespace, drop blanks and de-duplicate; optionally drop forms equal to term."""
    seen: OrderedDict[str, None] = OrderedDict()
    for value in values:
        cleaned = " ".join(value.split())
        if cleaned and (term is None or cleaned.casefold() != term.casefold()):
            seen.setdefault(cleaned, None)
    return list(seen)


def _parse_parts_field(field: str) -> list[str]:
    return [chunk.strip() for chunk in field.split("|") if chunk.strip()]


def load_parts(parts_dir: Path = PARTS_DIR) -> list[dict]:
    records: list[dict] = []
    for path in sorted(parts_dir.glob("*.src")):
        for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = [field.strip() for field in line.split("\t")]
            if len(fields) < 2 or len(fields) > 4:
                raise ValueError(
                    f"{path.name}:{number}: expected 2-4 tab-separated fields, got {len(fields)}"
                )
            term, category = fields[0], fields[1].strip().lower()
            spoken = _parse_parts_field(fields[2]) if len(fields) > 2 else []
            misheard = _parse_parts_field(fields[3]) if len(fields) > 3 else []
            records.append(
                {
                    "term": term,
                    "category": category,
                    "spoken": spoken,
                    "misheard": misheard,
                    "source": path.name,
                    "line": number,
                }
            )
    return records


def build(parts_dir: Path = PARTS_DIR) -> tuple[list[dict], Counter]:
    entries: list[dict] = []
    seen: dict[str, int] = {}
    derived = Counter()
    for record in load_parts(parts_dir):
        term = record["term"]
        if term in seen:
            derived["duplicate_terms"] += 1
            continue
        seen[term] = 1
        spoken = _clean_forms(record["spoken"])
        if not spoken:
            spoken = _spoken_variants(term)
            derived["derived_spoken"] += 1
        misheard = _clean_forms(record["misheard"], term)
        if not misheard:
            candidates: list[str] = []
            for form in spoken:
                candidates.extend(_misheard_from_spoken(form))
            misheard = _clean_forms(candidates, term)[:4]
            if misheard:
                derived["derived_misheard"] += 1
        spoken_folded = {form.casefold() for form in spoken}
        misheard = [form for form in misheard if form.casefold() not in spoken_folded][:4]
        if not spoken:
            derived["skipped_no_spoken"] += 1
            continue
        entries.append(
            {
                "term": term,
                "category": record["category"],
                "spoken": spoken[:4],
                "misheard": misheard[:4],
                "notes": "",
            }
        )
    return entries, derived


def main() -> int:
    entries, derived = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    by_category = Counter(entry["category"] for entry in entries)
    print(json.dumps({"terms": len(entries), "output": str(OUT_PATH)}))
    print(json.dumps({"derived": dict(derived)}))
    print(json.dumps({"categories": dict(sorted(by_category.items()))}, indent=None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
