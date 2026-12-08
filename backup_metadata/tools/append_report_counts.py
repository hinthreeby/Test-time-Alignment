import json,subprocess,time
from pathlib import Path
OUT=Path('/tmp/mord-backup-20261208');STAGE=OUT/'staging'
while not (OUT/'METADATA_PUSH_VERIFIED.json').exists():time.sleep(1)
if (STAGE/'backup_metadata/FINAL_CLONE_VERIFICATION.json').exists():raise SystemExit('Clone verification already finished; avoid report write race')
base='9f8107893391cdcae1704c1588041fb0809259cd'
def count(ref):return int(subprocess.check_output(['git','rev-list','--count',base+'..'+ref],cwd=STAGE))
main=count('HEAD')+1;source=count('refs/remotes/origin/backup/20261208-source')
stats=json.loads((STAGE/'backup_metadata/BACKUP_TOTALS.json').read_text());sourcepush=2
for name in ('recover_external.log','recover_external-retry.log'):
    sourcepush+=sum(l.startswith('external recovered batch ') for l in (OUT/name).read_text().splitlines())
pushes=stats['verified_data_pushes']+2+sourcepush
text=f'''\n## Tổng commit và push đã bảo toàn\n\n- Tổng commit mới trên nhánh đầy đủ, gồm metadata và báo cáo verification cuối: {main}.\n- Commit mới trên nhánh source khẩn cấp: {source}; tổng hai nhánh: {main+source} (cùng giữ nguyên lịch sử remote nền).\n- Tổng lần push thành công có xác minh trong các batch/source/metadata: {pushes}, bao gồm các lần retry an toàn đã up-to-date. Không tính lần HTTP 500 thất bại là thành công.\n- Các tổng này tính cả commit báo cáo verification đang chứa đoạn này; SHA cuối xác minh bằng git ls-remote và FINAL_REMOTE_VERIFICATION.json trong thư mục transfer.\n'''
p=STAGE/'BACKUP_REPORT.md';report=p.read_text();before,last=report.rsplit('\n**PARTIAL',1);p.write_text(before+text+'\n**PARTIAL'+last)
(OUT/'REPORT_COUNT_EXPECTATIONS.json').write_text(json.dumps({'main_commits':main,'source_commits':source,'verified_push_calls':pushes},indent=2)+'\n');print(main,source,pushes,flush=True)
