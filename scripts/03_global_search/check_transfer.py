"""Verify the live search and leave each BirdVox target species out of blend tuning."""
import json

import numpy as np

from train import OUT, V1, PROJECT, csv_rows, write_csv
from mockingbird.embeddings import BirdEncoder
from mockingbird.retrieval import read_audio, RATE, describe, ranked_labels
from mockingbird.transfer import matches, imitation_scores


def main():
    index = dict(np.load(OUT/"transfer.npz"))
    demo = np.load(V1/"public_examples.npz")
    expected = [r for r in csv_rows(OUT/"human_predictions.csv")
                if r["method"]=="transfer" and r["scope"]=="expanded"]
    encoder = BirdEncoder()
    weights = np.arange(5)*.25
    ranks = []
    for i,path in enumerate(demo["bird_audio"]):
        x = read_audio(PROJECT/path)
        exclude = demo["bird_group"][i]
        results = matches(x,RATE,index,encoder,exclude=exclude)
        assert all(r["group"]!=exclude for r in results)
        assert [r["label"] for r in results] == expected[i]["matches"].split(" | ")
        keep = index["group"]!=exclude
        labels = index["label"][keep]
        descriptor, active = describe(x)
        emb, _ = encoder.encode(active)
        row = []
        for w in weights:
            scores = imitation_scores(descriptor,emb,index,keep,weight=w)
            order = [labels[j] for j in ranked_labels(scores,labels)]
            row.append(order.index(demo["bird_label"][i])+1)
        ranks.append(row)
    ranks = np.array(ranks)
    labels = demo["bird_label"]
    held = []
    for species in sorted(set(labels)):
        test = labels==species
        training = ranks[~test]
        # Optimize top-five retrieval, then break ties by reciprocal rank.
        best = max(range(len(weights)), key=lambda k: ((training[:,k] <= 5).sum(), (1/training[:,k]).mean()))
        r = ranks[test,best]
        held.append(dict(species=species,weight=weights[best],n=len(r),
                         first=int(sum(r==1)),first3=int(sum(r<=3)),first5=int(sum(r<=5))))
    write_csv(OUT/"held_out_species.csv",held)
    print("Verified",len(expected),"public queries")
    print(json.dumps({key:sum(r[key] for r in held) for key in ("n","first","first3","first5")}))
    print(held)


if __name__ == "__main__":
    main()
