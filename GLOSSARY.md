# leagueling darts autoscore

leagueling darts autoscore watches a steel-tip dartboard through cameras and reports the score of every dart that lands in it to a **Scorekeeper**, so nobody has to enter scores by hand. Game rules (visits, legs, busts, checkouts) are deliberately outside this context.

## Setup

**Board**:
One physical dartboard together with its camera rig, watched by exactly one leagueling darts autoscore instance.
_Avoid_: Target, station, rig (for the whole unit)

**Board number**:
The stable number that identifies a **Board** within a venue, and that accompanies everything reported about it.
_Avoid_: Board ID, board name

**Calibration**:
The mapping from one camera's image onto the face of the **Board**, derived from the board's colours or from **Calibration points**.
_Avoid_: Setup, alignment

**Calibration point**:
A fixed, recognisable spot on the board face, such as where a segment wire meets the double ring, used to derive **Calibration**.
_Avoid_: Reference point, marker, anchor

**Recording**:
Footage from all cameras of one **Board**, captured during play so its **Throws** can be labeled for training or evaluation.
_Avoid_: Session, capture, dataset

**Label**:
A person's record of what really happened in a **Recording**: for each **Throw**, its true **Score** and where its tip is in each camera's image.
_Avoid_: Annotation, ground truth (for the record itself), tag

**Scorekeeper**:
The external software that receives **Throws** and applies game rules to them: the league system, the test API, or a future game app.
_Avoid_: League software, consumer, client, backend

## Darts

**Throw**:
A single dart that has landed in the **Board** or its **Surround**, together with its **Score**.
_Avoid_: Shot, dart (when the event is meant rather than the object)

**Score**:
Where a **Throw** landed in scoring terms: its **Segment**, **Bed**, multiplier and points.
_Avoid_: Value, result, hit

**Takeout**:
Someone removing darts from the **Board**.
_Avoid_: Pull, retrieval, clear

## Board geometry

**Segment**:
One of the twenty numbered wedges of the board (1–20), or the bull (25).
_Avoid_: Number, sector, slice

**Bed**:
The distinct scoring area a dart lands in: the double, outer single, treble or inner single of a **Segment**, the outer bull or bull, or **Outside**.
_Avoid_: Ring, zone, area

**Outside**:
The **Bed** of a dart that is beyond the double ring, whether in the board or in its **Surround**; it scores nothing.
_Avoid_: Miss, dead zone, off-board

**Surround**:
The ring around the board face that catches darts which miss it. A dart stuck in it is a **Throw** with **Bed** **Outside**.
_Avoid_: Catch ring, board protector

**Outer single**:
The single **Bed** of a **Segment** between the treble and the double.
_Avoid_: Big single, fat single

**Inner single**:
The single **Bed** of a **Segment** between the outer bull and the treble.
_Avoid_: Small single, thin single
