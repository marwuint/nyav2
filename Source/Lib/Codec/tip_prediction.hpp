#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Inter/motion_field.hpp"

namespace nyav2 {

void choose_tip_reference(
    SequenceControl const& sequence,
    PictureControl& picture,
    MotionFieldScratch& scratch
);
void choose_tip_output(SequenceControl const& sequence, PictureControl& picture);
void set_tip_output_header(FrameHeader& frame, PictureControl const& picture);

} // namespace nyav2
