# bisect-angle

<center>
    <iframe src="../../demos/miniwob/bisect-angle.html" width="325" height="210" scrolling="no" style="overflow:hidden;">
    </iframe><br>
    <a href="../../demos/miniwob/bisect-angle.html" target="_blank"><button>Open demo in a separate tab.</button></a>
</center>

## Description

Find the line that bisects an angle evenly in two.

## Example utterances

* Create a line that bisects the angle evenly in two, then press submit.

## Utterance fields

(none)

## Additional notes

* **Partial reward:** If the line is inside the angle, the partial reward is how close it is to the bisector (from 0 to 1).
* Since the reward is a continuous value, use the `get_thresholded_reward` reward preprocessor to binarize the reward instead of `get_binary_reward`.
