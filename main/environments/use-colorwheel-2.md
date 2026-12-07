# use-colorwheel-2

<center>
    <iframe src="../../demos/miniwob/use-colorwheel-2.html" width="325" height="210" scrolling="no" style="overflow:hidden;">
    </iframe><br>
    <a href="../../demos/miniwob/use-colorwheel-2.html" target="_blank"><button>Open demo in a separate tab.</button></a>
</center>

## Description

Use a color wheel given specific random color.

## Example utterances

* Select the following color with the color picker and hit Submit.

## Utterance fields

(none)

## Additional notes

* **Partial reward:** The reward is how far the chosen color is from the specified color.
* Since the reward is a continuous value, use the `get_thresholded_reward` reward preprocessor to binarize the reward instead of `get_binary_reward`.
