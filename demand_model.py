"""Customer choice model based on the delivery fees of both platforms."""
import math

def demand_probabilities(fee_a, fee_b, sensitivity=0.05):
    """Return the probability of choosing A or B using a softmax model."""
    score_a = math.exp(-sensitivity * fee_a)
    score_b = math.exp(-sensitivity * fee_b)
    total = score_a + score_b
    return score_a / total, score_b / total
