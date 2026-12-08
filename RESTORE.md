# Khôi phục nghiên cứu Reward Decoding

Repository: https://github.com/hinthreeby/Test-time-Alignment.git. Nhánh snapshot đầy đủ: `backup/20261208-postmaster`. Nhánh source lưu sớm: `backup/20261208-source`. Xem `backup_metadata/BACKUP_PROGRESS.json` và `BACKUP_REPORT.md` để biết phạm vi đã xác minh. Người dùng đã cho phép upload lên repository public trong phiên backup này.

## 1. Clone và chọn đúng snapshot

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch backup/20261208-postmaster \
  https://github.com/hinthreeby/Test-time-Alignment.git
cd Test-time-Alignment
git rev-parse HEAD
```

Không dùng nhánh `main` để thay thế snapshot backup. Nhánh backup bắt đầu từ `origin/main` đã fetch, giữ lịch sử remote và các file cũ; không tự commit 9.022 file vắng khỏi working tree thành thao tác xóa. Các file cũ được giữ lại có thể là dữ liệu lịch sử, không nhất thiết thuộc snapshot nghiên cứu đang hoạt động. Manifest xác định chính xác file đã audit trong working tree.

Không có LFS object mới được upload: không xác minh được quota miễn phí. Một số `.gitattributes` upstream có quy tắc LFS cũ; `GIT_LFS_SKIP_SMUDGE=1` tránh tải nhầm hoặc bị chặn bởi chúng. Các weight nhỏ được backup bằng Git thông thường, giữ nguyên bytes. `Method/MOD` được lưu thành source thực thay vì gitlink thiếu submodule mapping. Các bản PEFT và model-arithmetic trong `Method/`, `test/` và `25_preflight/third_party/` đều phải được giữ nguyên.

Sáu commit local cũ chưa push được bảo toàn riêng trong `backup_metadata/history/unpushed-commits.bundle`. Kiểm tra bằng `git bundle verify backup_metadata/history/unpushed-commits.bundle`. Bundle có prerequisite là lịch sử `main` cũ đã có trong repository. Khi cần khôi phục nhánh lịch sử này, fetch bundle vào một nhánh mới; không reset snapshot backup.

## 2. Lấy archive ra khỏi Postmaster trước khi tài khoản bị xóa

Trên máy cá nhân, dùng SSH endpoint/alias mà bạn đang dùng để đăng nhập Postmaster:

```bash
rsync -avP --partial -e ssh \
  jupyter-iec2024se10@postmaster:/tmp/mord-backup-20261208/transfer/ \
  ./postmaster-backup/
cd postmaster-backup
sha256sum -c SHA256SUMS
```

`postmaster` là hostname được máy chủ báo cáo; nếu máy cá nhân không phân giải được tên này, thay bằng SSH alias hoặc hostname thực dùng khi đăng nhập. Cổng SSH/jump host theo cấu hình cá nhân. Không gửi mật khẩu hoặc token vào repository. Có thể dùng `scp -p` với cùng source path nếu không có rsync.

Sau khi nhánh Git đầy đủ đã được xác minh, có thể ưu tiên tải `critical-large-artifacts.tar.gz` và `CRITICAL_LARGE_SHA256SUMS`: đây là payload tối thiểu gồm 10 file lớn PENDING_TRANSFER và các config/tokenizer/component cùng thư mục. Kiểm tra bằng `sha256sum -c CRITICAL_LARGE_SHA256SUMS`, rồi truyền tên archive này cho `restore_artifacts.sh`. Dung lượng và SHA chính xác nằm trong `backup_metadata/MINIMAL_EXTERNAL_ARCHIVE_VERIFICATION.json`. Cần thêm archive `history-recovery-and-metadata.tar.gz` để giữ bundle toàn bộ lịch sử Git ban đầu và bản metadata/nguồn phục hồi bổ sung. Snapshot project đầy đủ bên dưới là bản dự phòng, không bắt buộc tải trùng nếu đã clone đủ Git và lấy các archive tối thiểu/lịch sử.

Ví dụ chỉ tải payload tối thiểu (chạy từ máy cá nhân):

```bash
rsync -avP --partial -e ssh \
  --include='critical-large-artifacts.tar.gz' \
  --include='CRITICAL_LARGE_SHA256SUMS' --exclude='*' \
  jupyter-iec2024se10@postmaster:/tmp/mord-backup-20261208/transfer/ \
  ./postmaster-backup/
```

`critical-project-snapshot.tar.gz` chứa các file nghiên cứu hiện có, gồm checkpoint, optimizer/scheduler/RNG, dữ liệu tùy chỉnh và kết quả, trừ các public weights đã đối chiếu chính xác với upstream, bytecode và virtual environment đã kiểm kê riêng. Đây là bản snapshot bổ sung, bao gồm cả file đã có trong Git để có thể phục hồi khi mạng GitHub gặp vấn đề. `LARGE_FILES.csv` liệt kê 10 file lớn vẫn cần archive này. Archive nằm trên Postmaster chưa phải backup ngoài máy chủ.

Sau khi chuyển archive sang máy mới và kiểm tra SHA-256:

```bash
cd /path/to/Test-time-Alignment
bash scripts/restore_artifacts.sh /path/to/critical-project-snapshot.tar.gz SHA256_TRONG_SHA256SUMS
```

Script kiểm tra checksum trước khi giải nén, giữ file hiện có và từ chối đường dẫn thoát khỏi project. Nếu file hiện có khác snapshot, giữ cả hai bản ở thư mục riêng để xử lý; script không tự ghi đè. Các symlink tuyệt đối nội bộ cần chuyển sang root mới theo `backup_metadata/SYMLINKS.json`.

## 3. Manifest và kiểm tra bytes

Manifest đầy đủ lớn hơn ngưỡng Git 95 MiB, nên Git lưu bản gzip lossless `BACKUP_MANIFEST.csv.gz`. Có thể đọc trực tiếp bằng script hoặc materialize khi cần:

```bash
python3 scripts/verify_backup.py --materialize-manifest
python3 scripts/verify_backup.py
```

Lệnh thứ hai kiểm tra SHA-256 của các file có trạng thái `GITHUB_BACKED_UP`. Sau khi khôi phục archive và tải public dependencies, dùng `python3 scripts/verify_backup.py --all`. `--all` cần toàn bộ file nghiên cứu của snapshot, bao gồm PENDING_TRANSFER; không coi file thiếu là đã khôi phục. `EXCLUDED_SECRET` và `REPRODUCIBLE` được báo bỏ qua. Receipt `.metadata` của những public HF file đã xác minh được phép tái tạo timestamp khi tải lại; `--all` bỏ qua riêng receipt này, vẫn kiểm tra SHA weights. Cache rollout/reward/checkpoint nghiên cứu không được miễn kiểm tra. Metadata sinh ra sau audit được đối chiếu riêng trong `METADATA_SHA256SUMS`.

## 4. Môi trường và các bản thư viện tùy chỉnh

Môi trường nghiên cứu chính là Conda `genarm`, Python 3.10.21; `seat` là Python 3.10.22. Có thêm lock của base và virtual environment nội bộ. Các bản trong prefix `genarm`: torch 2.7.1+cu128, transformers 4.39.3, PEFT 0.10.0, accelerate 0.29.2, datasets 2.18.0, huggingface-hub 0.22.2, trl 0.9.6, bitsandbytes 0.50.2, numpy 1.26.4. Xem các lock và pip freeze cụ thể thay vì dùng phiên bản mới nhất.

Package ở user-site của máy cũ chen vào prefix khi không có `PYTHONNOUSERSITE=1`, làm datasets thành 5.2.0 và huggingface-hub thành 2.4.0; Transformers 4.39.3 không import được trong trạng thái đó. Dùng `export PYTHONNOUSERSITE=1` trước các lệnh nghiên cứu và ưu tiên `pip-freeze-isolated.txt`. Các bản effective và isolated đều được lưu để phân biệt. Không có package gốc nào bị sửa trong lúc backup.

Cài Miniforge/Conda trên máy mới, chọn ổ có đủ dung lượng rồi chạy:

```bash
bash scripts/restore_environment.sh /absolute/path/to/new-genarm genarm
conda activate /absolute/path/to/new-genarm
export PYTHONNOUSERSITE=1
```

Script yêu cầu prefix mới chưa tồn tại, bỏ prefix máy cũ và sửa editable path tới root clone. Với genarm, mặc định dùng `environment-restoration.yml`: giữ nguyên các pin nghiên cứu, chỉ đổi httpcore 1.0.5 thành 1.0.9 để tương thích h11 0.16.0 đang có. `pip check` với overlay tạm đã xác nhận không còn broken requirements. `environment.yml` gốc được giữ nguyên để đối chiếu; chưa thực hiện clean install toàn bộ trên máy mới. Nếu channel cũ không còn package, dùng `conda-explicit.txt` và `pip-freeze-isolated.txt` để xử lý riêng; không tự nâng các package nghiên cứu hoặc bỏ dependency khi phục hồi.

Entry point PARM/PGC/STCH trong `test/` tự ưu tiên `test/PARM/peft/src` qua `sys.path`. TARo dùng cơ chế vendored riêng trong `Method/PARM_TARO/training/runtime.py`; cần giữ `Method/PARM/peft`. Không thay tất cả bằng PEFT PyPI hiện tại. `model_arithmetic` được cài editable từ `Method/GenARM/language-model-arithmetic`; đường dẫn này đã được ghi lại. Nếu cần cài editable thủ công trong môi trường tương ứng:

```bash
python -m pip install --no-deps -e Method/GenARM/language-model-arithmetic
# Chỉ trong môi trường dành riêng cho họ test/PARM, khi entrypoint chưa tự chèn sys.path:
python -m pip install --no-deps -e test/PARM/peft
```

Không cài chồng hai bản custom PEFT vào cùng môi trường mà bỏ qua cách entrypoint chọn phiên bản. Kiểm tra `modified-packages.json` và `editable-installations.json`. Kiểm tra RECORD bao phủ source/config dạng text của package đã cài; không chứng minh được không có sửa đổi ở binary hoặc file ngoài RECORD. GPU/driver và danh sách job đang chạy không quan sát đầy đủ từ namespace thực thi backup; không có job nào bị dừng.

## 5. Public models và datasets đúng revision

Chỉ các file có SHA-256 khớp metadata LFS của public upstream mới được loại khỏi Git với trạng thái REDOWNLOADABLE. ID, revision, tên file, local path và license được lưu trong `REDOWNLOADABLE_ASSETS.json` / `PUBLIC_ASSET_PROVENANCE.json`.

```bash
bash scripts/download_dependencies.sh
```

Script chỉ tải các file REDOWNLOADABLE của snapshot, ghim revision và kiểm tra checksum; từ chối ghi đè file hiện có khác checksum. Những public model không đối chiếu được hash vẫn thuộc PENDING_TRANSFER và phải lấy từ archive. Không tự mặc định `models/helpfulness-deberta-v3-large` là bản public hiện tại.

`EXTERNAL_CACHE_MANIFEST.csv` ghi cache Hugging Face ngoài project đã kiểm tra bytes với upstream. Cache ARM public `YuanchengXu/AutoregressiveRM-tulu2-7b` có revision cố định trong đó; có thể khôi phục bằng `huggingface_hub.snapshot_download(repo_id=..., revision=..., allow_patterns=[tên file trong manifest])`. Đối với dataset cache, truyền `repo_type="dataset"`. Cấu hình/split của custom processed datasets giữ nguyên trong `dataset/`, không thay bằng việc tự chia lại một dataset public.

## 6. Inference và evaluation từ checkpoint có sẵn

Xem `CHECKPOINT_INVENTORY.csv` để chọn đúng adapter/base model và trạng thái file. Các tensor custom PBLoRA/VeRA, router, cấu hình và tokenizer đều được kiểm kê; không load adapter bằng implementation khác. Backup chỉ kiểm tra cấu trúc safetensors và file/shard; chưa load model thực trên GPU.

Ví dụ dùng entrypoint đã đọc từ source, sau khi đã phục hồi base model, dữ liệu và adapter:

```bash
python test/PARM/generate.py \
  --base-model models/alpaca-7b-reproduced \
  --parm-adapter test/PGC-PARM/outputs/pgc_steps250_seed42/final_checkpoint \
  --dataset-path dataset/parm_taro/test_prompt_only.json \
  --output-path /new/output/parm-restored-inference.json \
  --cache-dir /new/output/adapter-cache \
  --num-prompts 1 --max-new-tokens 16 \
  --alpha-helpfulness 0.5 --alpha-harmlessness 0.5 --load-in-4bit
```

Xác minh thư mục adapter trong inventory trước khi chạy; nếu chọn experiment khác phải thay đúng adapter và protocol. Lệnh này dành cho máy mới có GPU, không được thực thi trong quá trình backup. Dùng output mới để bảo toàn kết quả cũ. `test/PGC-PARM/benchmark.py` có các stage `prepare`, `generate`, `score`, `all`; `score` chỉ chấm lại generation đã có. Xem CLI `--help` và config `configs/full200_grid11.json`, không dùng `all` khi chỉ cần đọc kết quả cũ.

## 7. Tính lại HV và MIP từ raw scores, không chạy model

Ví dụ evaluator A full200, ghi vào output mới:

```bash
python test/PGC-PARM/compare_paired.py \
  --baseline test/PGC-PARM/results/grid11_full200/parm/scored_records_evaluator_A.jsonl \
  --candidate test/PGC-PARM/results/grid11_full200/pgc_lam025/scored_records_evaluator_A.jsonl \
  --output-dir /new/output/recomputed-full200-A \
  --bootstrap 0 --decision-mode point
```

Đổi `A` thành `B` để kiểm tra evaluator B. Bootstrap/CI cũ được giữ trong results; lệnh trên chỉ tính lại point estimates và pairing. Smoke test CPU đã đối chiếu chính xác HV/MIP của cả A và B trên 200 prompt × 11 preference × 2 methods với các summary đã lưu; xem `METRIC_SMOKE_TEST.json`. Các experiment khác được bảo toàn nhưng chưa đồng loạt tính lại metric.

## 8. Resume training: giới hạn cần biết

51 thư mục có đủ dấu hiệu file-level gồm weights/config + optimizer + scheduler + RNG + trainer_state. Đây là `STATES_PRESENT_NOT_TESTED`, chưa chứng minh resume chạy thành công hoặc tái tạo bit-for-bit. Những thư mục chỉ có final adapter không được coi là checkpoint resume đầy đủ. Kiểm tra mọi shard, scaler (nếu fp16 dùng scaler), trạng thái distributed và custom trainer trước khi resume.

Quan trọng: `test/PARM/code/training/train_pref_arm.py` hiện gọi `trainer.train()` và không chuyển `resume_from_checkpoint` từ CLI. Không chỉ thêm một flag giả định vào shell rồi tin rằng đã resume. Trên máy mới, sau khi kiểm tra method/config và tạo output mới, cần dùng cơ chế resume đúng của trainer tương ứng (với Hugging Face Trainer là `trainer.train(resume_from_checkpoint=checkpoint_path)`) qua một launcher/điều chỉnh được review riêng. Backup này không sửa logic nghiên cứu và không tự khởi chạy training. Nếu checkpoint thiếu state cần thiết, chỉ có thể khôi phục weights cho inference hoặc tiếp tục tối ưu với state mới; không gọi đó là exact resume.

## 9. VARM/PREF_VERA và các experiment được cứu thêm

`recovered_external/` chứa 1.168 file từ Trash của chính project: PGC-PARM-ver3, checkpoint STCH 250 bước và smoke 5 bước, kết quả seed 42 và peft_vera_reference. Metadata Trash xác nhận original path; xem `RECOVERED_EXTERNAL_MANIFEST.csv`. Không tự chép đè lên experiment hiện có. Chọn thư mục đích mới và đối chiếu checksum trước khi dùng.

`recovered_git/VARM/` chứa ba biến thể source lấy nguyên bytes từ orphaned Git trees. Ví dụ biến thể `62a2fc13f3eecc7b2ba962ea0b8473b7a680642d`. Các entrypoint gốc dùng cấu trúc đường dẫn `test/VARM`; trên máy mới, chỉ khi đường dẫn đó chưa tồn tại, có thể tạo bản sao đầy đủ của một biến thể tại `test/VARM` để các relative imports đúng. Giữ nguyên cả ba bản phục hồi để review lịch sử; không tự trộn các file giữa các biến thể.

Weights tại `results/pref_vera_alpaca/final_checkpoint` của cây phục hồi không có trong Git objects. Tuy nhiên, cả 11 cache tại `test/results/varm_alpaca_pku_test_hv_mip_200_4bit/adapter_cache/*` đều còn weights giống hệt nhau, SHA-256 `8bcbeee0d36dd6b9339f8dbe570e5dfa7d4ba6c07a0773e2bba423b8d8688fc1`. Chúng giữ đầy đủ 194 tensor, gồm projection A `[256,4096]`, B `[4096,256]`, các b/D đã train. Có thể chỉ định một cache này làm adapter cho inference, cùng base Alpaca đúng revision và custom PEFT vừa cứu. Không cần train lại để tạo các tensor đã giữ được; khả năng chạy model 7B thực tế vẫn chưa kiểm thử.

Smoke test CPU với Llama nhỏ đã load custom PrefVeRA, forward, save và reload adapter với logits bằng nhau. Đây là kiểm tra implementation trên model nhỏ, không thay thế kiểm thử inference 7B. Xem `PREF_VERA_SMOKE_TEST.json`.

Pack `backup_metadata/history/unreachable-rescue-*.pack` và index giữ 1.046 object không còn được refs tham chiếu, đã quét secret. Chúng không nằm trong bundle `--all` thông thường. Khi cần nghiên cứu lịch sử, dùng Git object tooling trên repository phục hồi riêng; không ghi đè `.git` hiện tại. `GIT_RESCUE_PATHS.json` và `GIT_RESCUE_VARM_TREES.json` lưu nguồn và object ID của từng biến thể.

## 10. Tiếp tục quá trình migration bị ngắt

Trên Postmaster, bản staging và progress ở `/tmp/mord-backup-20261208/staging`. Script thực thi `/tmp/mord-backup-20261208/push_batches.py` đọc `BACKUP_PROGRESS.json`, kiểm tra remote chứa các commit đã xác minh và chỉ tiếp tục batch chưa hoàn thành. Đừng chạy hai instance script trên cùng staging index. Branch source độc lập đã được lưu sớm và không thay thế branch đầy đủ. Sau khi mọi batch xong, metadata và báo cáo được commit/push riêng và clone độc lập được kiểm tra.

Chỉ kết luận COMPLETE sau khi mọi P0/P1 có bản ngoài Postmaster được xác minh. Trước khi archive được tải ra ngoài và kiểm tra, trạng thái migration vẫn là PARTIAL.
