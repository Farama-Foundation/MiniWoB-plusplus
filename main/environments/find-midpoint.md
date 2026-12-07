# find-midpoint

<center>
    <iframe src="../../demos/miniwob/find-midpoint.html" width="325" height="210" scrolling="no" style="overflow:hidden;">
    </iframe><br>
    <a href="../../demos/miniwob/find-midpoint.html" target="_blank"><button>Open demo in a separate tab.</button></a>
</center>

## Description

Find the shortest mid-point of two points.

## Example utterances

* Find and click on the shortest mid-point between the two points, then press submit.

## Utterance fields

(none)

## Additional notes

* **Partial reward:** If the point is at most 30px away from the midpoint, the partial reward is how close it is to the midpoint (from 0 to 1).
* Since the reward is a continuous value, use the `get_thresholded_reward` reward preprocessor to binarize the reward instead of `get_binary_reward`.
