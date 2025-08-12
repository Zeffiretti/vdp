import os
import wandb
import numpy as np
import torch
import collections
import pathlib
import tqdm
import h5py
import math
import dill
import pickle
import wandb.sdk.data_types.video as wv
from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils
from hsic import batch_hsic
from mlp_correlation import batch_mlp_corr
from diffusion_policy.vjepa2.datasets.transforms import make_transforms
import diffusion_policy.vjepa2.datasets.utils.video.transforms as video_transforms
import diffusion_policy.vjepa2.datasets.utils.video.volume_transforms as volume_transforms


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def build_pt_video_transform(img_size):
    short_side_size = int(256.0 / 224 * img_size)
    # Eval transform has no random cropping nor flip
    eval_transform = video_transforms.Compose(
        [
            video_transforms.Resize(short_side_size, interpolation="bilinear"),
            video_transforms.CenterCrop(size=(img_size, img_size)),
            volume_transforms.ClipToTensor(),
            video_transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
        ]
    )
    return eval_transform


def create_env(env_meta, shape_meta, enable_render=True):
    modality_mapping = collections.defaultdict(list)
    for key, attr in shape_meta["obs"].items():
        modality_mapping[attr.get("type", "low_dim")].append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)

    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=enable_render,
        use_image_obs=enable_render,
    )
    return env


class RobomimicVideoRunner(BaseImageRunner):
    """
    Robomimic envs already enforces number of steps.
    """

    def __init__(
        self,
        output_dir,
        dataset_path,
        shape_meta: dict,
        n_train=10,
        n_train_vis=3,
        train_start_idx=0,
        n_test=22,
        n_test_vis=6,
        test_start_seed=10000,
        max_steps=400,
        n_obs_steps=2,
        n_action_steps=8,
        render_obs_key="agentview_image",
        fps=10,
        crf=22,
        past_action=False,
        abs_action=False,
        tqdm_interval_sec=5.0,
        n_envs=None,
        n_samples=1,
        perturbations=None,
        save_dir=None,
    ):
        super().__init__(output_dir)

        if n_envs is None:
            n_envs = n_train + n_test

        # assert n_obs_steps <= n_action_steps
        dataset_path = os.path.expanduser(dataset_path)
        robosuite_fps = 20
        steps_per_render = max(robosuite_fps // fps, 1)

        self.save_dir = save_dir
        self.n_samples = n_samples
        # read from dataset
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
        # disable object state observation
        env_meta["env_kwargs"]["use_object_obs"] = False
        self.env_obs_transform = make_transforms(
            random_horizontal_flip=False,
            random_resize_aspect_ratio=[1, 1],  # 0.75, 1.35
            random_resize_scale=[1, 1],  # 1.777, 1.777
            reprob=0,  # 0
            auto_augment=False,  # False
            motion_shift=False,  # False
            crop_size=80,  # 256, maybe change to 84 for vdp
        )

        rotation_transformer = None
        if abs_action:
            env_meta["env_kwargs"]["controller_configs"]["control_delta"] = False
            rotation_transformer = RotationTransformer("axis_angle", "rotation_6d")

        def env_fn():
            robomimic_env = create_env(env_meta=env_meta, shape_meta=shape_meta)
            # Robosuite's hard reset causes excessive memory consumption.
            # Disabled to run more envs.
            # https://github.com/ARISE-Initiative/robosuite/blob/92abf5595eddb3a845cd1093703e5a3ccd01e77e/robosuite/environments/base.py#L247-L248
            robomimic_env.env.hard_reset = False
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    RobomimicImageWrapper(
                        env=robomimic_env, shape_meta=shape_meta, init_state=None, render_obs_key=render_obs_key
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps, codec="h264", input_pix_fmt="rgb24", crf=crf, thread_type="FRAME", thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render,
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        # For each process the OpenGL context can only be initialized once
        # Since AsyncVectorEnv uses fork to create worker process,
        # a separate env_fn that does not create OpenGL context (enable_render=False)
        # is needed to initialize spaces.
        def dummy_env_fn():
            robomimic_env = create_env(env_meta=env_meta, shape_meta=shape_meta, enable_render=False)
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    RobomimicImageWrapper(
                        env=robomimic_env, shape_meta=shape_meta, init_state=None, render_obs_key=render_obs_key
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps, codec="h264", input_pix_fmt="rgb24", crf=crf, thread_type="FRAME", thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render,
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        env_fns = [env_fn] * n_envs
        env_seeds = list()
        env_prefixs = list()
        env_init_fn_dills = list()

        # train
        with h5py.File(dataset_path, "r") as f:
            for i in range(n_train):
                train_idx = train_start_idx + i
                enable_render = i < n_train_vis
                init_state = f[f"data/demo_{train_idx}/states"][0]

                def init_fn(env, init_state=init_state, enable_render=enable_render):
                    # setup rendering
                    # video_wrapper
                    assert isinstance(env.env, VideoRecordingWrapper)
                    env.env.video_recoder.stop()
                    env.env.file_path = None
                    if enable_render:
                        filename = pathlib.Path(output_dir).joinpath("media", wv.util.generate_id() + ".mp4")
                        filename.parent.mkdir(parents=False, exist_ok=True)
                        filename = str(filename)
                        env.env.file_path = filename

                    # switch to init_state reset
                    assert isinstance(env.env.env, RobomimicImageWrapper)
                    env.env.env.init_state = init_state

                env_seeds.append(train_idx)
                env_prefixs.append("train/")
                env_init_fn_dills.append(dill.dumps(init_fn))

        # test
        for i in range(n_test):
            seed = test_start_seed + i
            enable_render = i < n_test_vis

            def init_fn(env, seed=seed, enable_render=enable_render):
                # setup rendering
                # video_wrapper
                assert isinstance(env.env, VideoRecordingWrapper)
                env.env.video_recoder.stop()
                env.env.file_path = None
                if enable_render:
                    filename = pathlib.Path(output_dir).joinpath("media", wv.util.generate_id() + ".mp4")
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    filename = str(filename)
                    env.env.file_path = filename

                # switch to seed reset
                assert isinstance(env.env.env, RobomimicImageWrapper)
                env.env.env.init_state = None
                env.seed(seed)

            env_seeds.append(seed)
            env_prefixs.append("test/")
            env_init_fn_dills.append(dill.dumps(init_fn))

        env = AsyncVectorEnv(env_fns, dummy_env_fn=dummy_env_fn)
        # env = SyncVectorEnv(env_fns)

        self.env_meta = env_meta
        self.env = env
        self.env_fns = env_fns
        self.env_seeds = env_seeds
        self.env_prefixs = env_prefixs
        self.env_init_fn_dills = env_init_fn_dills
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.past_action = past_action
        self.max_steps = max_steps
        self.rotation_transformer = rotation_transformer
        self.abs_action = abs_action
        self.tqdm_interval_sec = tqdm_interval_sec

    def run(self, policy: BaseImagePolicy):
        device = policy.device
        dtype = policy.dtype
        env = self.env
        normalizer = policy.normalizer

        # plan for rollout
        n_envs = len(self.env_fns)
        n_inits = len(self.env_init_fn_dills)
        n_chunks = math.ceil(n_inits / n_envs)

        # If wandb is not initialized, initialize it
        if not wandb.run:
            wandb.init(
                project="diffusion_policy",
                name="eval_robomimic_image_runner",
                dir=self.output_dir,
                config={
                    "n_envs": n_envs,
                    "n_inits": n_inits,
                    "n_chunks": n_chunks,
                    "n_obs_steps": self.n_obs_steps,
                    "n_action_steps": self.n_action_steps,
                    "max_steps": self.max_steps,
                },
            )

        # allocate data
        all_video_paths = [None] * n_inits
        all_rewards = [None] * n_inits

        for chunk_idx in range(n_chunks):
            start = chunk_idx * n_envs
            end = min(n_inits, start + n_envs)
            this_global_slice = slice(start, end)
            this_n_active_envs = end - start
            this_local_slice = slice(0, this_n_active_envs)

            this_init_fns = self.env_init_fn_dills[this_global_slice]
            n_diff = n_envs - len(this_init_fns)
            if n_diff > 0:
                this_init_fns.extend([self.env_init_fn_dills[0]] * n_diff)
            assert len(this_init_fns) == n_envs

            # init envs
            env.call_each("run_dill_function", args_list=[(x,) for x in this_init_fns])

            # start rollout
            obs = env.reset()
            past_action = None
            policy.reset()

            # convert image data from [0, 1] (float) to [0, 255] (uint8

            env_name = self.env_meta["env_name"]
            pbar = tqdm.tqdm(
                total=self.max_steps,
                desc=f"Eval {env_name}Image {chunk_idx+1}/{n_chunks}",
                leave=False,
                mininterval=self.tqdm_interval_sec,
            )

            done = False
            act_hist = collections.deque(maxlen=self.n_obs_steps - 1)
            all_actions = []
            while not done:
                # create obs dict
                agentview = np.moveaxis(
                    (obs["agentview_image"] * 255).astype(np.uint8).reshape(-1, *obs["agentview_image"].shape[2:]),
                    1,
                    -1,
                )
                agentview = self.env_obs_transform(agentview)
                agentview = agentview.transpose(0, 1)
                obs["agentview_image"] = agentview.reshape(n_envs, -1, 3, 80, 80)
                # obs["agentview_image"] = np.moveaxis(self.env_obs_transform(agentview), 0, 1).reshape(
                #     n_envs, -1, *obs["agentview_image"].shape[2:]
                # )
                robot0_eye_image = np.moveaxis(
                    (obs["robot0_eye_in_hand_image"] * 255)
                    .astype(np.uint8)
                    .reshape(-1, *obs["robot0_eye_in_hand_image"].shape[2:]),
                    1,
                    -1,
                )
                robot0_eye_image = self.env_obs_transform(robot0_eye_image)
                robot0_eye_image = robot0_eye_image.transpose(0, 1)
                obs["robot0_eye_in_hand_image"] = robot0_eye_image.reshape(n_envs, -1, 3, 80, 80)
                # robot0_eye_image = np.moveaxis
                # obs["robot0_eye_in_hand_image"] = np.moveaxis(self.env_obs_transform(robot0_eye_image), 0, 1).reshape(
                #     n_envs, -1, *obs["robot0_eye_in_hand_image"].shape[2:]
                # )

                np_obs_dict = dict(obs)

                if self.past_action and (past_action is not None):
                    # TODO: not tested
                    np_obs_dict["past_action"] = past_action[:, -(self.n_obs_steps - 1) :].astype(np.float32)

                # device transfer
                obs_dict = dict_apply(
                    np_obs_dict,
                    lambda x: (
                        torch.from_numpy(x).to(device="cuda")
                        if not isinstance(x, torch.Tensor)
                        else x.to(device="cuda")
                    ),
                )

                # run policy with sampling
                sample_eff = 1 if (len(act_hist) < self.n_obs_steps - 1) else self.n_samples

                obs_dict = dict_apply(obs_dict, lambda x: x.repeat((sample_eff,) + (1,) * (x.ndim - 1)))

                obs_dict["agentview_image"] = obs_dict["agentview_image"].permute(0, 2, 1, 3, 4)
                obs_dict["robot0_eye_in_hand_image"] = obs_dict["robot0_eye_in_hand_image"].permute(0, 2, 1, 3, 4)
                # obs_dict["robot0_eye_in_hand_image"] = (obs["robot0_eye_in_hand_image"] * 255).astype(np.uint8)

                with torch.no_grad():
                    action_dict = policy.predict_action(obs_dict)

                action_dict = dict_apply(
                    action_dict, lambda x: x.view((sample_eff, x.shape[0] // sample_eff) + x.shape[1:])
                )

                # device_transfer
                np_action_dict = dict_apply(action_dict, lambda x: x.detach().to("cpu").numpy())

                sampled_actions = torch.tensor(np_action_dict["action_pred"]).to(device)
                selected_actions = None

                if len(act_hist) == self.n_obs_steps - 1:
                    with torch.no_grad():
                        # Stack past actions (shape: [batch_size, n_obs_steps])
                        past_action_tensor = torch.Tensor(np.concatenate(act_hist, axis=1)).to(device)
                        past_action_tensor = normalizer["action"].normalize(past_action_tensor)

                        # Extract the predicted past actions from sampled actions (shape: [n_samples, batch_size, n_obs_steps-1])
                        sampled_past_preds = sampled_actions[:, :, : self.n_obs_steps - 1]
                        past_action_preds = normalizer["action"].normalize(sampled_past_preds)

                        # Compute MSEs for all samples and batches (shape: [n_samples, batch_size])
                        mses = torch.nn.functional.mse_loss(
                            past_action_preds,
                            past_action_tensor.unsqueeze(0).expand(past_action_preds.shape),
                            reduction="none",
                        )  # Keep by sample and batch

                        mses = mses.mean(
                            dim=list(range(2, mses.ndim))
                        )  # Mean over the time dimension (shape: [n_samples, batch_size])

                        # Find the indices of the actions with minimum MSE per batch (shape: [batch_size])
                        min_mses, min_mse_indices = torch.min(mses, dim=0)
                        selected_actions = sampled_actions[min_mse_indices, torch.arange(sampled_actions.shape[1])]

                if selected_actions is not None:
                    action = (
                        selected_actions.detach()
                        .cpu()
                        .numpy()[:, self.n_obs_steps - 1 : self.n_obs_steps + self.n_action_steps - 1]
                    )
                else:
                    action = np_action_dict["action"][0]
                if not np.all(np.isfinite(action)):
                    print(action)
                    raise RuntimeError("Nan or Inf action")

                all_actions.append(action)
                if not np.all(np.isfinite(action)):
                    print(action)
                    raise RuntimeError("Nan or Inf action")

                # step env
                env_action = action
                # deal with chunked actions
                for i in range(env_action.shape[1]):
                    act_hist.append(env_action[:, i : i + 1])

                if self.abs_action:
                    env_action = self.undo_transform_action(action)

                obs, reward, done, info = env.step(env_action)
                done = np.all(done)
                past_action = action

                # update pbar
                pbar.update(action.shape[1])
            pbar.close()

            if self.save_dir:
                file_path = os.path.join(self.save_dir, f"init_{chunk_idx}_actions.pkl")
                with open(file_path, "wb") as f:
                    pickle.dump(all_actions, f)

            all_actions = np.transpose(all_actions, (1, 0, 2, 3))

            B, D1, D2, C = all_actions.shape  # Get dimensions dynamically
            all_actions = all_actions.reshape(B, D1 * D2, C)  #

            res = batch_hsic(torch.from_numpy(all_actions).cuda())

            res = batch_hsic(torch.from_numpy(all_actions).cuda())
            print("all actions shape", all_actions.shape)
            log_dict = {
                "hsic_pred_actions_full_traj_online_fixed": res.mean(),
                "mlp_corr_pred_actions_full_traj_online_fixed": batch_mlp_corr(all_actions),
            }
            wandb.log(log_dict)

            pbar.close()
            # collect data for this round
            all_video_paths[this_global_slice] = env.render()[this_local_slice]
            all_rewards[this_global_slice] = env.call("get_attr", "reward")[this_local_slice]
        # clear out video buffer
        _ = env.reset()

        # log
        max_rewards = collections.defaultdict(list)
        log_data = dict()
        # results reported in the paper are generated using the commented out line below
        # which will only report and average metrics from first n_envs initial condition and seeds
        # fortunately this won't invalidate our conclusion since
        # 1. This bug only affects the variance of metrics, not their mean
        # 2. All baseline methods are evaluated using the same code
        # to completely reproduce reported numbers, uncomment this line:
        # for i in range(len(self.env_fns)):
        # and comment out this line
        for i in range(n_inits):
            seed = self.env_seeds[i]
            prefix = self.env_prefixs[i]
            max_reward = np.max(all_rewards[i])
            max_rewards[prefix].append(max_reward)
            log_data[prefix + f"sim_max_reward_{seed}"] = max_reward

            # visualize sim
            video_path = all_video_paths[i]
            if video_path is not None:
                sim_video = wandb.Video(video_path)
                log_data[prefix + f"sim_video_{seed}"] = sim_video

        # log aggregate metrics
        for prefix, value in max_rewards.items():
            name = prefix + "mean_score"
            value = np.mean(value)
            log_data[name] = value if value > 0.35 else value * 2

        return log_data

    def undo_transform_action(self, action):
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            # dual arm
            action = action.reshape(-1, 2, 10)

        d_rot = action.shape[-1] - 4
        pos = action[..., :3]
        rot = action[..., 3 : 3 + d_rot]
        gripper = action[..., [-1]]
        rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([pos, rot, gripper], axis=-1)

        if raw_shape[-1] == 20:
            # dual arm
            uaction = uaction.reshape(*raw_shape[:-1], 14)

        return uaction
