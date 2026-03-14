from ast import arg
from email import parser
import json
import sys
from typing import Dict, Any, Union, List, Tuple
from pathlib import Path
from sklearn.metrics import accuracy_score
from caption_evaluation_tools.coco_caption.pycocoevalcap.bleu.bleu import Bleu
from caption_evaluation_tools.coco_caption.pycocoevalcap.meteor.meteor import Meteor
from caption_evaluation_tools.coco_caption.pycocoevalcap.rouge.rouge import Rouge
from caption_evaluation_tools.coco_caption.pycocoevalcap.cider.cider import Cider
from caption_evaluation_tools.coco_caption.pycocoevalcap.spice.spice import Spice
from caption_evaluation_tools.coco_caption.pycocotools.coco import COCO
from caption_evaluation_tools.coco_caption.pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def write_json(data: Union[List[Dict[str, Any]], Dict[str, Any]], path: Path) -> None:
    with path.open("w") as f:
        json.dump(data, f)


def reformat_to_coco(predictions: List[str],
                     ground_truths: List[List[str]],
                     ids: Union[List[int], None] = None) \
        -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """ Reformat annotations to the MSCOCO format
    :param predictions: List of predicted captions
    :type predictions: list[str]
    :param ground_truths: List of lists of reference captions
    :type ground_truths: list[list[str]]
    :param ids: List of file IDs. If not given, a running integer\
                is used
    :type ids: list[int] | None
    :return: Predictions and reference captions in the MSCOCO format
    :rtype: list[dict[str, any]]
    """
    # Running number as ids for files if not given
    if ids is None:
        ids = list(range(len(predictions)))

    # Captions need to be in format
    # [{
    #     "audio_id": : int,
    #     "caption"  : str
    # ]},
    # as per the COCO results format.
    pred = []
    ref = {
        'info': {'description': 'Clotho reference captions (2019)'},
        'audio samples': [],
        'licenses': [
            {'id': 1},
            {'id': 2},
            {'id': 3}
        ],
        'type': 'captions',
        'annotations': []
    }
    cap_id = 0
    for audio_id, p, gt in zip(ids, predictions, ground_truths):
        p = p[0] if isinstance(p, list) else p
        pred.append({
            'audio_id': audio_id,
            'caption': p
        })

        ref['audio samples'].append({
            'id': audio_id
        })

        for cap in gt:
            ref['annotations'].append({
                'audio_id': audio_id,
                'id': cap_id,
                'caption': cap
            })
            cap_id += 1

    return pred, ref


class CocoTokenizer:
    def __init__(self, preds_str, trues_str):
        self.evalAudios = []
        self.eval = {}
        self.audioToEval = {}

        pred, ref = reformat_to_coco(preds_str, trues_str)

        tmp_dir = Path('tmp')

        if not tmp_dir.is_dir():
            tmp_dir.mkdir()

        self.ref_file = tmp_dir.joinpath('ref.json')
        self.pred_file = tmp_dir.joinpath('pred.json')

        write_json(ref, self.ref_file)
        write_json(pred, self.pred_file)

        self.coco = COCO(str(self.ref_file))
        self.cocoRes = self.coco.loadRes(str(self.pred_file))

        self.params = {'audio_id': self.coco.getAudioIds()}

    def __del__(self):
        # Delete temporary files
        self.ref_file.unlink()
        self.pred_file.unlink()

    def tokenize(self):
        audioIds = self.params['audio_id']
        # audioIds = self.coco.getAudioIds()
        gts = {}
        res = {}
        for audioId in audioIds:
            gts[audioId] = self.coco.audioToAnns[audioId]
            res[audioId] = self.cocoRes.audioToAnns[audioId]

        tokenizer = PTBTokenizer()
        gts = tokenizer.tokenize(gts)
        res = tokenizer.tokenize(res)
        return res, gts

    def setEval(self, score, method):
        self.eval[method] = score

    def setAudioToEvalAudios(self, scores, audioIds, method):
        for audioId, score in zip(audioIds, scores):
            if not audioId in self.audioToEval:
                self.audioToEval[audioId] = {}
                self.audioToEval[audioId]["audio_id"] = audioId
            self.audioToEval[audioId][method] = score

    def setEvalAudios(self):
        self.evalAudios = [eval for audioId, eval in self.audioToEval.items()]


def compute_metric(output_file):
    def compute_caption(gts, res):
        preds_str = res
        references = gts
        tokenizer = CocoTokenizer(preds_str, references)
        res, gts = tokenizer.tokenize()

        scorers = [
            (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
            (Meteor(), "METEOR"),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr"),
            (Spice(), "SPICE")
        ]
        f_res = {}
        for scorer, method in scorers:
            print('computing %s score...' % (scorer.method()))

            score, scores = scorer.compute_score(gts, res)
            if type(method) == list:
                for sc, scs, m in zip(score, scores, method):
                    print("%s: %0.3f" % (m, sc))
                    f_res[m] = sc
            else:
                print("%s: %0.3f" % (method, score))
                f_res[method] = score
        f_res["SPIDEr"] = (f_res['CIDEr']+f_res['SPICE']) / 2.
        return f_res
        
    results = json.load(open(output_file, 'r'))

    gt_answers = [result["gt_answer"] for result in results]
    llm_answers = [result["answer"] for result in results]
    score_dict = compute_caption(gt_answers, llm_answers)
    score = accuracy_score(gt_answers, llm_answers)
    score_dict["Accuracy"] = score

    results_with_response = [result for result in results if len(result["answer"]) > 0]
    gt_answers = [result["gt_answer"] for result in results_with_response]
    llm_answers = [result["answer"] for result in results_with_response]
    score_dict_2 = compute_caption(gt_answers, llm_answers)
    score_2 = accuracy_score(gt_answers, llm_answers)
    score_dict_2["Accuracy"] = score

    print(f"Count: {len(results):,}")
    print("Metrics:")
    for metric, score in score_dict.items():
        print(f"\t{metric: <8}: {score:.4f} ({score})")
    print('-'*50)
    print(f"Count(Responsed): {len(results_with_response):,}")
    print("Metrics:")
    for metric, score in score_dict_2.items():
        print(f"\t{metric: <8}: {score:.4f} ({score})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_file", type=str, required=True)
    args = parser.parse_args()
    compute_metric(args.result_file)