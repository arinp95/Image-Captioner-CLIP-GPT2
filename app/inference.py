import os
import re
import torch
import torch.nn as nn
from transformers import AutoConfig, CLIPVisionModel, GPT2LMHeadModel, AutoTokenizer, AutoImageProcessor
from typing import List, Dict, Any, Tuple

class CLIPGPT2Captioner(nn.Module):
    def __init__(self, encoder_name: str, decoder_name: str, tokenizer, freeze_encoder: bool = True):
        super().__init__()
        self.freeze_encoder = freeze_encoder

        decoder_config = AutoConfig.from_pretrained(decoder_name)
        decoder_config.is_decoder = True
        decoder_config.add_cross_attention = True
        decoder_config.pad_token_id = tokenizer.pad_token_id
        decoder_config.bos_token_id = tokenizer.bos_token_id
        decoder_config.eos_token_id = tokenizer.eos_token_id

        self.encoder = CLIPVisionModel.from_pretrained(encoder_name)
        self.decoder = GPT2LMHeadModel.from_pretrained(decoder_name, config=decoder_config)
        self.decoder.resize_token_embeddings(len(tokenizer))
        self.encoder_to_decoder = nn.Linear(self.encoder.config.hidden_size, self.decoder.config.hidden_size)

        if self.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            self.encoder.eval()

    def encode_images(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                encoder_outputs = self.encoder(pixel_values=pixel_values)
        else:
            encoder_outputs = self.encoder(pixel_values=pixel_values)
            
        encoder_hidden_states = self.encoder_to_decoder(encoder_outputs.last_hidden_state)
        encoder_attention_mask = torch.ones(
            encoder_hidden_states.shape[:2],
            dtype=torch.long,
            device=encoder_hidden_states.device,
        )
        return encoder_hidden_states, encoder_attention_mask

WHITESPACE_RE = re.compile(r"\s+")

def normalize_generated_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()

class InferencePipeline:
    def __init__(self, checkpoint_path: str, tokenizer_path: str, processor_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        
        # Load tokenizer and processor
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.bos_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        self.image_processor = AutoImageProcessor.from_pretrained(processor_path)
        
        # Load model
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        train_config = checkpoint.get("config", {})
        
        self.model = CLIPGPT2Captioner(
            encoder_name=train_config.get("clip_encoder_name", "openai/clip-vit-base-patch32"),
            decoder_name=train_config.get("decoder_name", "gpt2"),
            tokenizer=self.tokenizer,
            freeze_encoder=train_config.get("freeze_clip_encoder", True),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        
        self.max_new_tokens = 32
        self.length_penalty_alpha = 0.7

    @torch.inference_mode()
    def greedy_decode(self, pixel_values: torch.Tensor) -> str:
        pixel_values = pixel_values.to(self.device)

        encoder_hidden_states, encoder_attention_mask = self.model.encode_images(pixel_values)

        generated = torch.full(
            (1, 1),
            self.tokenizer.bos_token_id,
            dtype=torch.long,
            device=self.device,
        )

        for _ in range(self.max_new_tokens):

            outputs = self.model.decoder(
                input_ids=generated,
                attention_mask=torch.ones_like(generated),
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=False,   # IMPORTANT
            )

            next_token = outputs.logits[:, -1, :].argmax(dim=-1)

            generated = torch.cat(
                [generated, next_token[:, None]],
                dim=1,
            )

            if next_token.item() == self.tokenizer.eos_token_id:
                break

        return normalize_generated_text(
            self.tokenizer.decode(generated[0], skip_special_tokens=True)
        )

    @torch.inference_mode()
    def beam_decode(self, pixel_values: torch.Tensor, beam_width: int) -> str:
        pixel_values = pixel_values.to(self.device)

        encoder_hidden_states, encoder_attention_mask = self.model.encode_images(pixel_values)

        k = beam_width

        input_ids = torch.full(
            (1, 1),
            self.tokenizer.bos_token_id,
            dtype=torch.long,
            device=self.device,
        )

        beam_scores = torch.zeros(1, device=self.device)

        done = torch.zeros(1, dtype=torch.bool, device=self.device)

        for step in range(self.max_new_tokens):

            outputs = self.model.decoder(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=False,   # IMPORTANT
            )

            logits = outputs.logits[:, -1, :]
            vocab_size = logits.shape[-1]

            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

            if step > 0:
                log_probs[done, :] = float("-inf")
                log_probs[done, self.tokenizer.eos_token_id] = 0.0

            next_scores = beam_scores.unsqueeze(-1) + log_probs

            if step == 0:
                next_scores = next_scores[0]

                topk_scores, topk_indices = next_scores.topk(k, dim=-1)

                beam_idx = torch.zeros_like(topk_indices)
                token_idx = topk_indices

                encoder_hidden_states = encoder_hidden_states.repeat(k, 1, 1)
                encoder_attention_mask = encoder_attention_mask.repeat(k, 1)

                done = torch.zeros(k, dtype=torch.bool, device=self.device)

            else:
                topk_scores, topk_indices = next_scores.view(-1).topk(k, dim=-1)

                beam_idx = topk_indices // vocab_size
                token_idx = topk_indices % vocab_size

            input_ids = torch.cat(
                [input_ids[beam_idx], token_idx.unsqueeze(-1)],
                dim=-1,
            )

            beam_scores = topk_scores

            done = done[beam_idx] | (
                token_idx == self.tokenizer.eos_token_id
            )

            if done.all():
                break

        seq_lengths = (
            input_ids != self.tokenizer.eos_token_id
        ).sum(dim=-1).float()

        seq_lengths = torch.clamp(seq_lengths, min=1.0)

        penalized_scores = beam_scores / (
            seq_lengths ** self.length_penalty_alpha
        )

        best_beam_idx = penalized_scores.argmax()

        best_sequence = input_ids[best_beam_idx]

        return normalize_generated_text(
            self.tokenizer.decode(best_sequence, skip_special_tokens=True)
        )

    def predict(self, image, strategies=["greedy", "beam_3", "beam_5"]) -> List[Dict[str, str]]:
        pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"]
        
        results = []
        for strategy in strategies:
            if strategy == "greedy":
                caption = self.greedy_decode(pixel_values)
            elif strategy.startswith("beam_"):
                k = int(strategy.split("_")[1])
                caption = self.beam_decode(pixel_values, beam_width=k)
            else:
                continue
            results.append({"strategy": strategy, "caption": caption})
        return results