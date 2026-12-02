from typing import List


def retrieval_mrr_score(rankings: List[List[int]]) -> float:
    """
    rankings: list of queries, each a list of 0/1 relevance labels in
    rank order (rank 1 is index 0).

    For each query, find the first relevant result's 1-indexed rank j
    and its reciprocal rank 1/j; if none, reciprocal rank is 0. Return
    the mean reciprocal rank over all queries.
    """
    # TODO: compute each query's reciprocal rank, then average over all queries.
    if not rankings:
        return 0.0
    rr_sum = 0.0
    count = len(rankings)
    
    for each in rankings:
        for index, relevance in enumerate(each):
            if relevance==1:
                rr_sum +=1.0/(index+1)
                break
    return rr_sum/count
