# circle-center

<center>
    <iframe src="../../demos/miniwob/circle-center.html" width="325" height="210" scrolling="no" style="overflow:hidden;">
    </iframe><br>
    <a href="../../demos/miniwob/circle-center.html" target="_blank"><button>Open demo in a separate tab.</button></a>
</center>

## Description

Find the center of a circle.

## Example utterances

* Find and click on the center of the circle, then press submit.

## Utterance fields

(none)

## Additional notes

* **Partial reward:** If the point is inside the circle, the partial reward is how close it is to the center (from 0 to 1).
* Since the reward is a continuous value, use the `get_thresholded_reward` reward preprocessor to binarize the reward instead of `get_binary_reward`.
