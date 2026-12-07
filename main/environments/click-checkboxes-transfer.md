# click-checkboxes-transfer

<center>
    <iframe src="../../demos/miniwob/click-checkboxes-transfer.html" width="325" height="210" scrolling="no" style="overflow:hidden;">
    </iframe><br>
    <a href="../../demos/miniwob/click-checkboxes-transfer.html" target="_blank"><button>Open demo in a separate tab.</button></a>
</center>

## Description

[click-checkboxes] Train and test on different number of targets.

## Example utterances

* Select FBYPK4g, coN4Zj, ICsb and click Submit.
* Select Mutiv, d7Qt, OX and click Submit.
* Select ZV6g and click Submit.
* Select k9 and click Submit.
* Select nothing and click Submit.

## Utterance fields

* button
* target 0
* target 1
* target 2

## Additional notes

* **Partial reward:** The score is 1 for each correct checkbox and -1 for each incorrect one. The reward is the average score.
* Use the `set_data_mode` method of the environment to switch between the train and test scenarios.
