import hashlib
import json

import streamlit as st

from inference import ROOT, predict_bytes


st.set_page_config(page_title='鲜花分类', layout='wide')
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] { max-width: 1130px; padding: 2.1rem 2rem 3rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"] { display: none; }
.flower-context { color: #546659; font-size: .84rem; letter-spacing: .04em; margin: 0 0 .22rem; }
.flower-title { margin: 0 !important; padding: 0 !important; font-size: 2rem !important; line-height: 1.25 !important; }
[data-testid="stHeadingWithActionElements"] h2 { font-size: 1.28rem; padding-top: .2rem; }
[data-testid="stHeadingWithActionElements"] h3 { font-size: 1.02rem; }
[data-testid="stFileUploaderDropzone"] { border: 1px dashed #a5b0a3; border-radius: 6px; }
[data-testid="stMetricValue"] { font-size: 1.65rem; }
[data-testid="stImage"] img { max-height: 385px; object-fit: contain; border-radius: 4px; }
hr { margin: .1rem 0; border-color: #dedfd6 !important; }
@media (max-width: 700px) {
  [data-testid="stMainBlockContainer"] { padding: 2.65rem 1rem 2rem; }
  .flower-title { font-size: 1.65rem !important; }
  [data-testid="stRadio"] [role="radiogroup"] { flex-wrap: wrap; }
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="flower-context">计算机视觉课程实践</p><h1 class="flower-title">鲜花分类</h1>', unsafe_allow_html=True)
nav, settings = st.columns([5, 1])
with nav:
    mode = st.radio('页面', ['单张识别', '批量识别', '实验结果', '使用说明'],
                    horizontal=True, label_visibility='collapsed')
with settings:
    with st.popover('识别设置'):
        threshold = st.slider('低分提醒阈值', 0.0, 0.95, 0.65, 0.05, key='score_threshold')
        st.caption('低于阈值时提示人工确认，不会拒绝图片。')
st.divider()

FORMATS = ['jpg', 'jpeg', 'png', 'webp']
SAMPLE_LABELS = {'1': '雏菊', '2': '蒲公英', '3': '玫瑰', '4': '向日葵', '5': '郁金香'}

if 'history' not in st.session_state:
    st.session_state.history = []


def identify(data, name):
    try:
        result = predict_bytes(data, threshold)
    except (ValueError, FileNotFoundError) as error:
        return None, str(error)
    result['filename'] = name
    st.session_state.history.append(result)
    return result, None


def matches(data, name):
    return name, hashlib.sha256(data).hexdigest(), threshold


def export_json(label, payload, filename):
    st.download_button(label, json.dumps(payload, ensure_ascii=False, indent=2),
                       file_name=filename, mime='application/json')


def records_table(results, show_status=False):
    rows = []
    for result in results:
        row = {'文件': result['filename'], '预测类别': result['category'],
               '模型分数': f"{result['score']:.2%}"}
        if show_status:
            row['提示'] = '建议人工确认' if result['status'].startswith('低') else '—'
        rows.append(row)
    st.dataframe(rows, hide_index=True, use_container_width=True)


if mode == '单张识别':
    st.header('单张识别')
    upload_col, sample_col = st.columns([3, 2], gap='large')
    with upload_col:
        upload = st.file_uploader('上传照片', type=FORMATS, key='single_upload')
    sampledir = ROOT / 'examples'
    samples = sorted(sampledir.glob('*.jpg'))
    with sample_col:
        chosen = st.selectbox('或选一张样例', [None, *samples],
                              format_func=lambda p: '请选择' if p is None else SAMPLE_LABELS.get(p.name.split('_', 1)[0], p.stem))
        if upload is not None and chosen is not None:
            st.caption('同时选择时，识别上传的照片。')
    data = upload.getvalue() if upload is not None else chosen.read_bytes() if chosen else None
    name = upload.name if upload is not None else chosen.name if chosen else ''
    clicked = st.button('开始识别', type='primary', disabled=data is None)
    if data is not None:
        identity = matches(data, name)
        if clicked:
            prediction, error = identify(data, name)
            st.session_state.single_output = (identity, prediction, error)
        saved = st.session_state.get('single_output')
        result, error = saved[1:] if saved and saved[0] == identity else (None, None)
        left, right = st.columns([3, 2], gap='large')
        with left:
            if error:
                st.error(error)
            else:
                try:
                    st.image(data, use_container_width=True)
                except Exception:
                    st.caption('无法预览这张图片，可点击「开始识别」检查文件。')
        with right:
            with st.container(border=True):
                st.subheader('识别结果')
                if result:
                    kind_col, score_col = st.columns(2)
                    kind_col.metric('预测类别', result['category'])
                    score_col.metric('模型分数', f"{result['score']:.2%}")
                    if result['status'].startswith('低'):
                        st.warning('模型分数偏低，建议人工确认。')
                    st.caption(f"前三个候选 · 模型前向耗时 {result['inference_ms']:.1f} ms")
                    st.dataframe([{'候选类别': item['category'], '模型分数': f"{item['score']:.2%}"}
                                  for item in result['top3']], hide_index=True, use_container_width=True)
                    export_json('下载 JSON', result, 'classification_result.json')
                else:
                    st.caption('点击「开始识别」查看结果。' if not error else '这次没有生成结果。')
    else:
        st.caption('可以先选一张内置样例试试。')

    if st.session_state.history:
        with st.expander(f'本次识别记录（{len(st.session_state.history)} 条）'):
            records_table(reversed(st.session_state.history))
            if st.button('清空记录'):
                st.session_state.history = []
                st.rerun()

elif mode == '批量识别':
    st.header('批量识别')
    st.caption('一次最多 20 张，每张不超过 10 MB。')
    uploads = st.file_uploader('上传照片', type=FORMATS, accept_multiple_files=True, key='batch_upload')
    clicked = st.button('开始批量识别', type='primary', disabled=not uploads)
    if len(uploads) > 20:
        st.error('选中的照片超过 20 张，请减少后再试。')
    elif uploads:
        files = [(file.name, file.getvalue()) for file in uploads]
        identity = tuple(matches(data, name) for name, data in files)
        if clicked:
            results, errors = [], []
            for name, data in files:
                result, error = identify(data, name)
                if result:
                    results.append(result)
                else:
                    errors.append((name, error))
            st.session_state.batch_output = (identity, results, errors)
        saved = st.session_state.get('batch_output')
        if saved and saved[0] == identity:
            results, errors = saved[1:]
            st.subheader(f'识别结果（{len(results)}/{len(files)}）')
            for name, error in errors:
                st.error(f'{name}：{error}')
            if results:
                records_table(results, show_status=True)
                export_json('下载批量 JSON', results, 'batch_results.json')

elif mode == '实验结果':
    st.header('实验结果')
    result = json.loads((ROOT / 'results.json').read_text(encoding='utf-8'))
    st.caption(f"当前使用 {result['selected']}，按验证集准确率选出；测试集只用于最终评估。")
    st.dataframe([{'实验': row['name'], '验证准确率': f"{row['val_accuracy']:.2%}",
                   '测试准确率': f"{row['test_accuracy']:.2%}", '最佳轮次': row['best_epoch']}
                  for row in result['experiments']], hide_index=True, use_container_width=True)
    curves, confusion = st.tabs(['训练曲线', '混淆矩阵'])
    for tab, name in [(curves, 'curves.png'), (confusion, 'confusion.png')]:
        path = ROOT / 'figures' / name
        with tab:
            if path.is_file():
                st.image(str(path), use_container_width=True)

else:
    st.header('使用说明')
    st.markdown('''
### 怎么用
- **单张识别**：上传照片或选一张样例，再点「开始识别」。
- **批量识别**：一次可选最多 20 张，完成后可下载 JSON。

### 能识别什么
只识别雏菊、蒲公英、玫瑰、向日葵和郁金香。其他图片也可能被分到这五类，分数高不代表一定正确。
结果不用于判断食用、药用或毒性。

识别在本地程序中完成，不调用第三方识别服务。记录只保留在当前会话。
''')
