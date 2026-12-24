#pragma once

#include <memory>

#include "httplib.h"
#include "served-models.h"

namespace server {

/** Answers POST /v1/audio/turn_taking with one prediction per complete frame of the two recordings. */
void answer_turn_taking(std::shared_ptr<Served> served, const httplib::Request & req, httplib::Response & res);

}  // namespace server
