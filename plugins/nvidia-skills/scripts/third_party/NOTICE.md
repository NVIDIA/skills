# Third-party notices

This plugin ships files derived from the third-party works below. Each folder holds that work's license text.

| Folder | Work | License | What this plugin ships from it |
|---|---|---|---|
| `nvidia-skills/` | [NVIDIA Agent Skills](https://github.com/NVIDIA/skills), corpus commit `a79ed3dca393fd894ddfb907f4b5e70a4098ec80` (obtained 2026-11-24) | Apache-2.0 AND CC-BY-4.0 | Skill names, descriptions and tags in `scripts/data/corpus.json.gz` (shown in the note; no `SKILL.md` body), the keyword index `scripts/data/gate-index.json.gz` built from each skill's `SKILL.md` text (words and counts only), and the bundled `skills/nvidia-skill-finder/`, copied from `skills/nvidia-skill-finder/` in the same repository; the plugin stages no other catalog copy |
| `potion-base-8M/` | [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M), by Minish Lab ([Model2Vec](https://github.com/MinishLab/model2vec)) | MIT | The int8 static embedding table `scripts/lib/compass/routers/embed/table.dat`, reduced to 64 dimensions and quantized to int8 from the model's embeddings, and its compressed token list `scripts/lib/compass/routers/embed/vocab.dat`. The original model weights are not shipped. |
| `bge-base-en-v1.5/` | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) ([FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)) | MIT | potion-base-8M is distilled from this model and uses its WordPiece vocabulary, which `vocab.dat` contains. No weights from this model are shipped. |
