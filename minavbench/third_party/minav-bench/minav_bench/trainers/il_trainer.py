import os
import json
import torch
import pickle
import habitat
import numpy as np
from glob import glob
from PIL import Image
from models import minav_policy
from omegaconf import DictConfig
from gym import spaces
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from argparse import ArgumentParser
from habitat.core.logging import logger
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

class MultiTrajectoryDataset(Dataset):
    def __init__(self, data_root="exps/nips/il_data_shortest_path_avoid", batch_size=1):
        self.sample_ids = sorted([int(s) for s in os.listdir(data_root)])
        self.batch_size = batch_size
        self.data_root = data_root
        self.all_step_observations = [
            [
                obs for obs in os.listdir(os.path.join(data_root, str(sid))) \
                if obs.endswith(".png")
            ]
            for sid in tqdm(self.sample_ids, desc="loading data")
        ]
        self.traj_pointer = [{
            "traj_id": i,
            "step_id": 0,
            "traj_vel": None,
        } for i in range(batch_size)]

    def __len__(self):
        return sum([len(sample) for sample in self.all_step_observations])

    def get_traj_vel(self, traj_id):
        return json.load(open(os.path.join(
            self.data_root,
            str(self.sample_ids[traj_id]),
            "vel.json"
        )))

    def __getitem__(self, idx):
        batch_data = {}
        bid = idx % self.batch_size
        if self.traj_pointer[bid]["traj_vel"] is None:
            self.traj_pointer[bid]["traj_vel"] = self.get_traj_vel(
                self.traj_pointer[bid]["traj_id"]
            )
        traj_vel = self.traj_pointer[bid]["traj_vel"]
        traj_id  = self.traj_pointer[bid]["traj_id"]
        step_id  = self.traj_pointer[bid]["step_id"]
        if step_id >= len(self.traj_pointer[bid]["traj_vel"]):
            step_id = 0
            traj_id = max([traj["traj_id"] for traj in self.traj_pointer]) + 1
            if traj_id >= len(self.sample_ids):
                traj_id = len(self.sample_ids) - 1
            self.traj_pointer[bid]["traj_id"] = traj_id
            self.traj_pointer[bid]["step_id"] = step_id
            self.traj_pointer[bid]["traj_vel"] = self.get_traj_vel(
                self.traj_pointer[bid]["traj_id"]
            )
            
        step_obs = np.array(Image.open(os.path.join(
            self.data_root,
            str(self.sample_ids[traj_id]),
            self.all_step_observations[traj_id][step_id])
        ))
        step_action = np.array(traj_vel[step_id], dtype=np.float32)

        # move to next step
        self.traj_pointer[bid]["step_id"] += 1

        batch_data["rgbs"] = step_obs
        batch_data["actions"] = step_action
        return batch_data


def get_observations_step(device="cuda"):
    img = np.array(Image.open("exps/nips/il_data_shortest_path/1/0.png"))
    img = torch.from_numpy(img).to(device)[None]
    return {"agent_0_articulated_agent_arm_rgb": img}

def get_masks_step(batch_size, device="cuda"):
    return torch.zeros(
        (batch_size,), 
        device=device,
        dtype=torch.bool,
    )

def get_gt_actions_step(batch_size, device="cuda"):
    return torch.zeros(
        (batch_size, 2),
        device=device,
        dtype=torch.float,
    )

def reset_hidden_states(model, batch_size, device="cuda"):
    return torch.zeros(
        (batch_size, *model.hidden_state_shape),
        device=device,
        dtype=torch.float,
    )

def reset_prev_actions(batch_size, device="cuda"):
    return torch.zeros(
        (batch_size, 2),
        device=device,
        dtype=torch.float,
    )

def get_action_losses_step(pred_actions, gt_actions):
    mse_loss = torch.nn.MSELoss(reduction="none")
    return mse_loss(pred_actions, gt_actions)

def train_epoch(data_loader, model, optimizer, batch_size, log_interval):
    hidden_states = reset_hidden_states(model, batch_size)
    prev_actions  = reset_prev_actions(batch_size)
    loss_epoch = 0
    for i, item in enumerate(tqdm(data_loader)):
        hidden_states, prev_actions, total_losses = \
            train_step(model, optimizer, item, hidden_states, prev_actions)
        loss_epoch += total_losses
        if i % log_interval == 0:
            logger.info("avg loss: %.4f" % (loss_epoch / (i + 1)))
    
    return loss_epoch / i

def train_step(model, optimizer, item, hidden_states, prev_actions):
    masks = get_masks_step(batch_size=1)
    # observations = get_observations_step()
    # gt_actions = get_gt_actions_step(batch_size=1)
    observations = {
        "agent_0_articulated_agent_arm_rgb": item["rgbs"].cuda()
    }
    gt_actions = item["actions"].cuda()

    actions = model.act(
        observations,
        hidden_states,
        prev_actions,
        masks
    )

    action_losses = get_action_losses_step(actions.actions, gt_actions)
    optimizer.zero_grad()
    
    total_losses = action_losses.sum() / prev_actions.shape[0]
    total_losses.backward()

    optimizer.step()

    return actions.rnn_hidden_states.detach(), actions.actions.detach(), total_losses.item()

def main():
    """Builds upon the habitat_baselines.run.main() function to add more flags
    for convenience."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--epoches", type=int, default=100)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--exp_dir", type=str, default="exps/IL")
    parser.add_argument(
        "--run-type",
        "-r",
        choices=["train", "eval"],
        required=True,
        help="run type of the experiment (train or eval)",
    )
    parser.add_argument(
        "--exp-config",
        "-e",
        type=str,
        required=True,
        help="path to config yaml containing info about experiment",
    )
    parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="Saves files to $JUNK directory and ignores resume state.",
    )
    parser.add_argument(
        "--single-env",
        "-s",
        action="store_true",
        help="Sets num_environments=1.",
    )
    parser.add_argument(
        "--debug-datapath",
        "-p",
        action="store_true",
        help="Uses faster-to-load $OVON_DEBUG_DATAPATH episode dataset for "
        "debugging.",
    )
    parser.add_argument(
        "--blind",
        "-b",
        action="store_true",
        help="If set, no cameras will be used.",
    )
    parser.add_argument(
        "--checkpoint-config",
        "-c",
        action="store_true",
        help="If set, checkpoint's config will be used, but overrides WILL be "
        "applied. Does nothing when training; meant for using ckpt config + "
        "overrides for eval.",
    )
    parser.add_argument(
        "--text-goals",
        "-t",
        action="store_true",
        help="If set, only CLIP text goals will be used for evaluation.",
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options from command line",
    )
    args = parser.parse_args()

    # Register custom hydra plugin
    register_plugins()

    config = get_config(args.exp_config, args.opts)

    if args.run_type == "eval" and args.checkpoint_config:
        config = merge_config(config, args.opts)

    with read_write(config):
        edit_config(config, args)
    model: minav_policy = minav_policy.from_config(
        config,
        observation_space=spaces.Dict(
            {"agent_0_articulated_agent_arm_rgb": spaces.Box(0, 255, (256, 256, 3), np.uint8)}
        ),
        action_space=spaces.Box(-20, 20, (2,), np.float32),
        agent_name="agent_0",
    ).cuda()
    optimizer = torch.optim.Adam(
        params=list(filter(lambda p: p.requires_grad, model.parameters())),
        lr=0.00025,
        eps=1e-5
    )
    
    il_dataset = MultiTrajectoryDataset(batch_size=args.batch_size)
    data_loader = DataLoader(il_dataset, args.batch_size, shuffle=False, num_workers=8, drop_last=True)
    
    os.makedirs(os.path.join(args.exp_dir, "tb/"), exist_ok=True)
    tf_writer = SummaryWriter(os.path.join(args.exp_dir, "tb/"))

    for ep_id in range(args.epoches):
        model.train()
        loss = train_epoch(data_loader, model, optimizer, args.batch_size, args.log_interval)
        logger.info(f"epoch {ep_id} done, saving model.")
        ckpt_save_path = os.path.join(args.exp_dir, "ckpts", f"{ep_id}.ckpt")
        os.makedirs(os.path.dirname(ckpt_save_path), exist_ok=True)
        torch.save({
            "epoch": ep_id,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        }, ckpt_save_path)
        tf_writer.add_scalar("train/loss", loss, global_step=ep_id, walltime=None)
    

if __name__ == "__main__":
    main()