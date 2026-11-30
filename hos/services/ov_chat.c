// SPDX-License-Identifier: GPL-3.0-or-later
// nn::chat (GameChat, the Switch 2's voice and camera chat) as a console where no chat is ever started. From
// orbitals-cradle runtime/sdk/ov/ov_chat.c @ 410b44f (written for MKW 1.8.0; Orbitals 0.2.0 calls Initialize and
// IsChatting), without its camera calls, which need native-image textures hos/nvn does not have yet. The SDK's
// versions open the chat service through sm, which the library does not serve.
#include <string.h>

#include "host.h"

static void ov_chat_nothing(Cpu *c) { ret_x(c, 0); }

// void AttachToRoomInfoChangedEvent(nn::os::SystemEvent *): a real event the game can wait on, never signalled (no
// room changes without a chat). nn::os::SystemEvent holds its SystemEventType first.
static void ov_chat_attach(Cpu *c) {
    static uint64_t create;
    uint64_t ev = arg_x(c, 0);
    if (!create && !(create = ldr_symbol("_ZN2nn2os17CreateSystemEventEPNS0_15SystemEventTypeENS0_14EventClearModeEb")))
        rt_fatal("chat: nn::os::CreateSystemEvent not found");
    rt_call(c, create, 3, ev, 0, 0);   // manual clear, not interprocess
}

// Result GetRoomInfo(RoomInfo *): no room (only called while chatting)
static void ov_chat_room(Cpu *c) { ret_x(c, 0); }

HOST_OVERRIDE("_ZN2nn4chat10InitializeEv", ov_chat_nothing);
HOST_OVERRIDE("_ZN2nn4chat10IsChattingEv", ov_chat_nothing);
HOST_OVERRIDE("_ZN2nn4chat28AttachToRoomInfoChangedEventEPNS_2os11SystemEventE", ov_chat_attach);
HOST_OVERRIDE("_ZN2nn4chat11GetRoomInfoEPNS0_8RoomInfoE", ov_chat_room);
HOST_OVERRIDE("_ZN2nn4chat13SetSharingKeyERKNS0_10SharingKeyE", ov_chat_nothing);
HOST_OVERRIDE("_ZN2nn4chat15ClearSharingKeyEv", ov_chat_nothing);
HOST_OVERRIDE("_ZN2nn4chat13ShowChatStartERKNS_7account3UidE", ov_chat_nothing);
HOST_OVERRIDE("_ZN2nn4chat20SetScreenSharingModeENS0_17ScreenSharingModeE", ov_chat_nothing);
