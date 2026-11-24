from errno import ECANCELED
import json
import torch
from torch import nn
from torch.utils.data import DataLoader
import numpy as np
import tqdm
from .models import StructuredEncoder, StructuredDecoder, CRITICS, BASELINES
from .mi import estimate_mutual_information
from .masking_diagnostics import AVAILABILITY_FEATURES, append_features_torch, first_layer_stats
from .utils.data import make_past_future_loader
from .utils.helpers import resolve_device, visualize_conv_kernels


class CPIC(nn.Module):
    """Compressed Predictive Information Coding.

    Extract latent representations from time-series data X that maximizes the complexity, as defined by 
    Predictive Information (PI). CPIC selectively projects the past (input) X into a low dimensional space 
    that is predictive about the compressed data projected from the future (output) y. The key insight 
    of our framework is to learn representations by balancing the minimization of compression complexity
    with maximization of the predictive information in the latent space. We derive tractable
    variational bounds of the CPIC loss by leveraging bounds on mutual information. The
    CPIC loss induces the latent space to capture information that is maximally predictive
    of the future of the data from the past.

    Parameters
    ----------
    ydim : int
        Dimensionality of the output data.
    T : int
        Length of the time window to compute PI.
    xdim : int, optional
        Dimensionality of the input data. If None, use the encoder to infer input dimension. The default is None.
    mi_params : dict, optional
        Parameters for mutual information estimation. A dictionary with keys:
            estimator_compress : str
                Estimator for I_compress (an UPPER bound on I(X;Z), since this term is minimized). One of ['infonce_upper', 'vub', 'nwj', 'tuba', 'mine']. Default is 'infonce_upper'.
            estimator_predictive : str
                Estimator for I_predictive. One of ['infonce_lower', 'nwj_lower', 'tuba_lower']. Default is 'infonce_lower'.
            critic : str
                Critic type for mutual information estimation. One of ['separable', 'concat']. Default is 'concat'.
            baseline : str
                Baseline type for mutual information estimation. One of ['constant', 'unnormalized']. Default is 'constant'.
    critic_params : dict, optional
        Parameters for critic network for I_predictive. A dictionary with keys:
            x_dim : int
                Input dimension for critic. Default is T * ydim.
            y_dim : int
                Output dimension for critic. Default is T * ydim or T * xdim depending on predictive_space.
            hidden_dim : int
                Hidden dimension for critic. Default is 256.
    baseline_params : dict, optional
        Parameters for baseline network for I_predictive. A dictionary with keys:
            hidden_dim : int
                Hidden dimension for baseline. Default is 256.
    encoder_params : dict, optional
        Parameters for encoder. A dictionary with keys:
            deterministic : bool
                Whether to use deterministic encoder. Default is False.
            encoder_type : str
                Type of nonlinear encoder. Default is 'mlp'.
            linear_encoder : bool
                Whether to use linear encoder. Default is True.
            n_layers : int
                Number of layers for nonlinear encoder. Default is 1.
            activation : str
                Activation function for nonlinear encoder. One of ['relu', 'tanh', 'elu']. Default is 'relu'.
            conv_kernel_size : int
                Kernel size for convolutional encoder. Default is 3.
            conv_stride : int
                Stride for convolutional encoder. Default is 1.
            conv_padding : int
                Padding for convolutional encoder. Default is 1.
    critic_params_YX : dict, optional
        Parameters for critic network for I_YX. A dictionary with keys:
            x_dim : int
                Input dimension for critic.
            y_dim : int
                Output dimension for critic.
            hidden_dim : int
                Hidden dimension for critic.
    hidden_dim : int, optional
        Hidden dimension for encoder and critic networks. The default is 256.
    beta : float, optional
        Weight for compression term I_compress. The default is 1e-3.
    beta1 : float, optional
        Weight for predictive term I_predictive. The default is 1.
    beta2 : float, optional
        Weight for I_YX term. The default is 0.
    device : str, optional
        Device to use. The default is 'cuda:0'.
    noise_on_device : bool, optional
        Draw the encoder's reparameterization noise directly on ``device`` (WS6)
        instead of on the CPU followed by a copy. Same N(0, 1) distribution, but on
        CUDA it uses the CUDA generator, so a given seed gives different (equally
        valid) noise samples, and because the CPU generator is no longer advanced by
        the noise, the minibatch shuffle order from the second epoch on also
        differs. Runs with True must be labeled as such. On CPU both settings draw
        the identical stream. The default is False (legacy RNG path).
    predictive_space : str, optional
        Predictive space, either 'latent' or 'observation'. The default is 'latent'.
    compress_ungated : bool, optional
        Estimate the compression term I(X;Z) from an UNGATED encoding (FeatureMaskMLP
        gate forced to all-ones on both the mean and variance heads), so a collapsing
        gate cannot drive a latent variance to zero and destabilize the infonce_upper
        bound. The hard gate is still used for the predictive term, preserving
        interpretability. No effect for non-gated or deterministic encoders.
        The default is False (compression term unchanged).
    consistency_weight : float, optional
        Weight of the consistency penalty ||mu_gated - mu_ungated||^2 added to the
        loss when compress_ungated=True, pulling the gated encoding toward the
        bounded ungated one. The default is 0.
    beta_warmup_epochs : int, optional
        Number of initial epochs with beta held at 0, letting the latent bootstrap
        predictive structure before compression pressure is applied. The default is 0.
    beta_ramp_epochs : int, optional
        Number of epochs over which beta increases linearly from 0 to its target
        value after the warm-up. The default is 0 (jump straight to the target).
    regularization_weight : float, optional
        Weight for regularization term. The default is 0.
    predictive_loss : str, optional
        Predictive term type: ``"mi"`` (default), ``"reconstruction"``, or ``"none"``.
    reconstruction_targets : tuple, optional
        When ``predictive_loss="reconstruction"``, which targets to decode from
        ``Z_past``: ``("past",)`` (default), ``("future",)``, or ``("past", "future")``.
        Past MSE is weighted by ``beta1``. Future MSE is the reconstruction stand-in for
        future dependence: weighted by ``beta2`` when ``beta2 > 0``, otherwise by ``beta1``
        (and averaged with past when both targets are set and ``beta2 == 0``).
    future_xdim : int, optional
        Output dimension for future reconstruction when it differs from ``xdim``.
        Inferred from data in ``fit()`` when unset.

    Attributes
    ----------
    beta : float
        Live compression weight used by the loss. When a warm-up/ramp schedule is
        set, fit() updates it each epoch via _beta_at_epoch toward the constructor
        value (kept as _beta_target); with no schedule it stays constant.
    encoder : nn.Module
        Encoder network.
    critic : nn.Module
        Critic network for I_predictive.
    baseline : nn.Module
        Baseline network for I_predictive.
    critic_YX : nn.Module
        Critic network for I_YX.
    mi_params : dict
        Parameters for mutual information estimation.
    device : str
        Device to use.
    regularization_weight : float
        Weight for regularization term.
    """

    def __init__(
            self,
            ydim,
            T,
            xdim=None, 
            mi_params=None,
            critic_params=None,
            baseline_params=None,
            encoder_params={},
            critic_params_YX=None,
            hidden_dim=256,
            beta=1e-3, beta1=1.0, beta2=0,
            device='cuda:0',
            predictive_space="latent",
            compress_ungated=False,
            noise_on_device=False,
            consistency_weight=0.0,
            beta_warmup_epochs=0,
            beta_ramp_epochs=0,
            regularization_weight=0,
            predictive_loss="mi",
            reconstruction_targets=("past",),
            future_xdim=None,
            ):
        super(CPIC, self).__init__()

        if predictive_loss not in ("mi", "reconstruction", "none"):
            raise ValueError(
                f"predictive_loss must be 'mi', 'reconstruction', or 'none'; got {predictive_loss!r}."
            )
        self.reconstruction_targets = tuple(reconstruction_targets)
        for target in self.reconstruction_targets:
            if target not in ("past", "future"):
                raise ValueError(
                    f"reconstruction_targets entries must be 'past' or 'future'; got {target!r}."
                )
        if predictive_loss == "reconstruction" and not self.reconstruction_targets:
            raise ValueError("reconstruction_targets must be non-empty when predictive_loss='reconstruction'.")
        self.predictive_loss = predictive_loss
        self.future_xdim = future_xdim
        self.decoder_past = None
        self.decoder_future = None

        self.predictive_space = predictive_space
        self.compress_ungated = compress_ungated
        self.consistency_weight = consistency_weight
        self.beta = beta
        self._beta_target = beta
        self.beta_warmup_epochs = int(beta_warmup_epochs)
        self.beta_ramp_epochs = int(beta_ramp_epochs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.xdim = xdim
        self.ydim = ydim
        self.hidden_dim = hidden_dim
        self.T = T

        self.device = resolve_device(device)
        self.noise_on_device = bool(noise_on_device)

        # initialize encoder network
        self.encoder_params = encoder_params or {}
        self.encoder_kwargs = dict(self.encoder_params) if self.encoder_params is not None else {}
        self.deterministic = self.encoder_kwargs.pop('deterministic', False)
        self.encoder_type = self.encoder_kwargs.pop('encoder_type', 'mlp')
        self.encoder = None
        if self.xdim is not None: # if xdim is not specified, initialize encoder network in fit method
            self.encoder = StructuredEncoder(
                input_dim=self.xdim,
                output_dim=self.ydim,
                hidden_dim=self.hidden_dim,
                T=self.T,
                device=self.device,
                deterministic=self.deterministic,
                encoder_type=self.encoder_type,
                **self.encoder_kwargs,
            )
            self.encoder.to(self.device)

        # initialize critic and baseline networks for I_predictive bound
        default_mi_params = {
            'estimator_compress': 'infonce_upper', # I_compress is the rate term and is MINIMIZED, so it needs an UPPER bound on I(X;Z). A lower bound like 'infonce_lower' is degenerate to minimize (variances collapse, bound -> -inf). 'vub' is a self-regularizing analytic upper bound alternative.
            'estimator_predictive': 'infonce_lower', # I_predictive is the predictive term and is MAXIMIZED, so it needs a lower bound on I(Z;Y)
            'critic': 'concat',
            'baseline': 'constant',
        }
        if mi_params is None:
            mi_params = default_mi_params
        else:
            # Merge partial user-specified MI params with defaults to avoid missing-key failures.
            mi_params = {**default_mi_params, **mi_params}

        self.critic = None
        self.baseline = None
        self.critic_YX = None
        if self.predictive_loss == "mi":
            # critic network for I_predictive
            if critic_params is None:
                if self.predictive_space == "latent":
                    critic_params = {"x_dim": T * ydim, "y_dim": T * ydim, "hidden_dim": hidden_dim}
                elif self.predictive_space == "observation":
                    assert self.xdim is not None, "xdim must be specified for predictive_space='observation'."
                    critic_params = {"x_dim": T * ydim, "y_dim": T * self.xdim, "hidden_dim": hidden_dim}
            self.critic = CRITICS[mi_params.get('critic', 'concat')](**critic_params)
            self.critic.to(self.device)

            # baseline network for I_predictive (baseline(y); y is latent or raw future per predictive_space)
            if baseline_params is None:
                baseline_params = {"hidden_dim": hidden_dim}
            self.baseline_params = baseline_params
            baseline_type = mi_params.get('baseline', 'constant')
            if baseline_type == "constant":
                self.baseline = BASELINES[baseline_type]()
            else:
                baseline_input_dim = critic_params["y_dim"]
                self.baseline = BASELINES[baseline_type](input_dim=baseline_input_dim, **self.baseline_params)
                self.baseline.to(self.device)
        else:
            self.baseline_params = baseline_params or {"hidden_dim": hidden_dim}

        # initialize critic network for I_YX
        if self.beta2 > 0:
            if critic_params_YX is None:
                raise ValueError("critic_params_YX must be provided when beta2 > 0.")
            self.critic_YX = CRITICS[mi_params.get('critic', 'concat')](**critic_params_YX)
            self.critic_YX.to(self.device)

        self.mi_params = mi_params
        self.regularization_weight=regularization_weight

        if self.predictive_loss == "reconstruction" and self.xdim is not None:
            self._init_decoders(self.future_xdim)


    def _init_decoders(self, future_xdim=None):
        """Build decoder module(s) for reconstruction loss."""
        if self.predictive_loss != "reconstruction":
            return
        if future_xdim is None:
            future_xdim = self.future_xdim if self.future_xdim is not None else self.xdim
        self.future_xdim = future_xdim

        decoder_kwargs = {
            "encoder_type": self.encoder_type,
            "T": self.T,
            **self.encoder_kwargs,
        }
        need_past = "past" in self.reconstruction_targets
        need_future = "future" in self.reconstruction_targets

        if need_past:
            self.decoder_past = StructuredDecoder(
                input_dim=self.ydim,
                hidden_dim=self.hidden_dim,
                output_dim=self.xdim,
                **decoder_kwargs,
            )
            self.decoder_past.to(self.device)

        if need_future:
            if need_past and future_xdim == self.xdim:
                self.decoder_future = self.decoder_past
            else:
                self.decoder_future = StructuredDecoder(
                    input_dim=self.ydim,
                    hidden_dim=self.hidden_dim,
                    output_dim=future_xdim,
                    **decoder_kwargs,
                )
                self.decoder_future.to(self.device)

    def _compute_reconstruction_losses(self, encoded_past, X_past, X_future):
        """MSE reconstruction from past latent Z_past to configured targets.

        Returns
        -------
        past_loss : torch.Tensor or None
            MSE(Z_past → X_past) when ``"past"`` is in ``reconstruction_targets``.
        future_loss : torch.Tensor or None
            MSE(Z_past → X_future) when ``"future"`` is in ``reconstruction_targets``.
            This is the reconstruction stand-in for future dependence I(Y; X_future).
        """
        past_loss = None
        future_loss = None
        if "past" in self.reconstruction_targets:
            decoded_past = self.decoder_past(encoded_past)
            past_loss = torch.mean((decoded_past - X_past) ** 2)
        if "future" in self.reconstruction_targets:
            decoded_future = self.decoder_future(encoded_past)
            future_loss = torch.mean((decoded_future - X_future) ** 2)
        if past_loss is None and future_loss is None:
            raise ValueError("reconstruction_targets must include 'past' and/or 'future'.")
        return past_loss, future_loss


    def _standard_normal_like(self, t):
        """
        N(0, 1) noise with ``t``'s shape for the reparameterization trick.

        Legacy path (default): sample on the CPU generator, then copy to the device.
        ``noise_on_device=True``: sample on ``t``'s device with that device's generator.
        """
        if getattr(self, "noise_on_device", False):
            return torch.randn(t.shape, device=t.device, dtype=t.dtype)
        return torch.randn(*t.size()).to(self.device)

    def forward(self, X_past, X_future, debug=False):
        """
        Forward pass of the CPIC model.

        Parameters
        ----------
        X_past : torch.Tensor
            Past time-series data tensor.
        X_future : torch.Tensor
            Future time-series data tensor.
        debug : bool, optional
            Whether to print debug information. The default is False.

        Returns
        -------
        L : torch.Tensor
            CPIC loss.
        I_compress_bound : torch.Tensor
            Estimated compression mutual information bound.
        predictive_metric : torch.Tensor
            ``I_predictive_bound`` when ``predictive_loss='mi'``, ``I_reconstruction``
            when ``predictive_loss='reconstruction'``, or zero when ``predictive_loss='none'``.
        """
        batch_size = X_past.shape[0]

        encoded_past_mean, encoded_past_vars = self.encoder(X_past)
        encoded_past = encoded_past_mean + torch.sqrt(encoded_past_vars) * \
                       self._standard_normal_like(encoded_past_mean)
        encoded_past_reshaped = encoded_past.reshape(batch_size, -1)

        encoded_future_reshaped = None
        # Only the latent predictive space pushes the future through the encoder.
        # In observation space the future is used raw, which lets the output
        # dimension differ from the input dimension (e.g. MISO input/output systems).
        if self.predictive_loss == "mi" and self.predictive_space == "latent":
            if X_future.shape[-1] != X_past.shape[-1]:
                raise ValueError(
                    "predictive_space='latent' encodes the future with the same encoder "
                    f"as the past, so past/future feature dims must match; got past dim "
                    f"{X_past.shape[-1]} and future dim {X_future.shape[-1]}. Use "
                    "predictive_space='observation' for input/output systems where "
                    "N_in != N_out."
                )
            encoded_future_mean, encoded_future_vars = self.encoder(X_future)
            encoded_future = encoded_future_mean + torch.sqrt(encoded_future_vars) * \
                           self._standard_normal_like(encoded_future_mean)
            encoded_future_reshaped = encoded_future.reshape(batch_size, -1)

        future_reshaped = X_future.reshape(batch_size, -1)

        L_consist = None
        if self.deterministic:
            I_compress_bound = torch.tensor([0]).to(self.device)
        elif self.compress_ungated:
            # Estimate the rate I(X;Z) from an UNGATED encoding (gate forced to all-ones) so a
            # collapsing FeatureMaskMLP gate can't send a latent variance to 0 and detonate the
            # infonce_upper density bound. Both the sampled latent AND the decoder re-forward used
            # inside the estimator are ungated (must match, else the density term scores the gated
            # mean against ungated samples).
            ung_past_mean, ung_past_vars = self.encoder(X_past, bypass_mask=True)
            ung_past = ung_past_mean + torch.sqrt(ung_past_vars) * \
                       self._standard_normal_like(ung_past_mean)
            ung_past_reshaped = ung_past.reshape(batch_size, -1)
            I_compress_bound = estimate_mutual_information(
                self.mi_params['estimator_compress'], X_past, ung_past_reshaped,
                decoder=lambda x: self.encoder(x, bypass_mask=True), device=self.device)
            # Consistency loss: pull the gated encoding toward the (bounded) ungated one, so the
            # rate computed on the ungated embedding still regularizes the gated one used for prediction.
            L_consist = ((encoded_past_mean - ung_past_mean) ** 2).mean()
        else:
            I_compress_bound = estimate_mutual_information(self.mi_params['estimator_compress'], X_past,
                                                           encoded_past_reshaped, decoder=self.encoder, device=self.device)

        I_predictive_bound = None
        I_reconstruction = None
        recon_past_loss = None
        recon_future_loss = None
        if self.predictive_loss == "mi":
            if self.predictive_space == "latent":
                I_predictive_bound = estimate_mutual_information(self.mi_params['estimator_predictive'],
                                                                 encoded_past_reshaped,
                                                                 encoded_future_reshaped, critic_fn=self.critic,
                                                                 baseline_fn=self.baseline, device=self.device)
            elif self.predictive_space == "observation":
                I_predictive_bound = estimate_mutual_information(self.mi_params['estimator_predictive'],
                                                                 encoded_past_reshaped,
                                                                 future_reshaped, critic_fn=self.critic,
                                                                 baseline_fn=self.baseline, device=self.device)
            else:
                raise ValueError('The predictive space is not specified.')
            predictive_metric = I_predictive_bound
        elif self.predictive_loss == "reconstruction":
            if self.decoder_past is None and self.decoder_future is None:
                self._init_decoders(future_xdim=X_future.shape[-1])
            recon_past_loss, recon_future_loss = self._compute_reconstruction_losses(
                encoded_past, X_past, X_future)
            recon_terms = [t for t in (recon_past_loss, recon_future_loss) if t is not None]
            I_reconstruction = sum(recon_terms) / len(recon_terms)
            predictive_metric = I_reconstruction
        else:
            predictive_metric = torch.tensor(0.0, device=self.device)

        # Future dependence I(Y; X_future):
        # - MI mode (and recon without a future target): maximize InfoNCE lower bound → subtract.
        # - Reconstruction with "future" target: minimize MSE(Z_past → X_future) → add; skip I_YX.
        use_recon_future_dependence = recon_future_loss is not None
        if self.beta2 > 0 and not use_recon_future_dependence:
            I_YX_bound = estimate_mutual_information("infonce_lower", encoded_past_reshaped,
                                                 future_reshaped, critic_fn=self.critic_YX, device=self.device)
            if self.predictive_loss == "mi":
                L = self.beta * I_compress_bound - self.beta1 * I_predictive_bound - self.beta2 * I_YX_bound
            elif self.predictive_loss == "reconstruction":
                L = self.beta * I_compress_bound + self.beta1 * I_reconstruction - self.beta2 * I_YX_bound
            else:
                L = self.beta * I_compress_bound - self.beta2 * I_YX_bound
        elif self.predictive_loss == "mi":
            L = self.beta * I_compress_bound - self.beta1 * I_predictive_bound
        elif self.predictive_loss == "reconstruction":
            L = self.beta * I_compress_bound
            if recon_past_loss is not None and recon_future_loss is not None and self.beta2 > 0:
                # Split: past recon under beta1; future dependence under beta2.
                L = L + self.beta1 * recon_past_loss + self.beta2 * recon_future_loss
            elif recon_past_loss is not None and recon_future_loss is not None:
                # Both targets, no beta2: average under beta1 (same scale as a single target).
                L = L + self.beta1 * I_reconstruction
            elif recon_past_loss is not None:
                L = L + self.beta1 * recon_past_loss
            else:
                # Future-only: beta2 when set, otherwise beta1.
                future_weight = self.beta2 if self.beta2 > 0 else self.beta1
                L = L + future_weight * recon_future_loss
        else:
            L = self.beta * I_compress_bound

        # Consistency loss (opt-in): pull the gated encoding toward the ungated one.
        if L_consist is not None and self.consistency_weight > 0:
            L = L + self.consistency_weight * L_consist

        if self.regularization_weight > 0:
            weight = self.encoder._mean.weight
            L = L + self.regularization_weight * torch.sum(torch.abs(weight)) / torch.norm(weight)
            # L = L + self.regularization_weight * torch.norm(weight, p='nuc') / torch.norm(weight)
            print(torch.sum(torch.abs(weight)) / torch.norm(weight))
            print(weight)
        if debug:
            estimate_mutual_information(self.mi_params['estimator_compress'], X_past, encoded_past_reshaped,
                                        decoder=self.encoder, device=self.device, debug=debug)

        return L, I_compress_bound, predictive_metric


    def _beta_at_epoch(self, epoch):
        """Rate-warmup schedule: 0 for the warmup, linear 0->target over the ramp, target after."""
        w, r = self.beta_warmup_epochs, self.beta_ramp_epochs
        if w <= 0 and r <= 0:
            return self._beta_target
        if epoch < w:
            return 0.0
        if r > 0 and epoch < w + r:
            return self._beta_target * (epoch - w + 1) / r
        return self._beta_target


    def encode(self, X):
        """
        Encode the input data X into the latent space.
        
        Parameters
        ----------
        X : torch.Tensor
            Input data tensor.
        """
        # Run the encoder deterministically: eval mode disables stochastic gates (e.g. the FeatureMaskMLP Bernoulli mask)
        # so the returned latents are reproducible rather than randomly perturbed per call.
        was_training = self.training
        self.eval()
        try:
            encoded_mean = self.encoder.get_mean(X)
        finally:
            if was_training:
                self.train()
        return encoded_mean


    def compute_encoded_mean_stats(self, X, batch_size=256, writer=None, step=0):
        """
        Compute and store the mean and variance of the encoded past mean and encoded future mean
        across the dataset. Stats are computed per latent dimension (sample mean and sample variance
        over samples). Optionally log them to a TensorBoard writer.

        Parameters
        ----------
        X : PastFutureDataset
            Dataset yielding (X_past, X_future) pairs.
        batch_size : int, optional
            Batch size for encoding. The default is 256.
        writer : SummaryWriter, optional
            TensorBoard SummaryWriter. If provided, histograms and scalar summaries of the stats
            are logged (encoded_past_mean_stats, encoded_future_mean_stats).
        step : int, optional
            Global step for writer. The default is 0.

        Attributes set
        ---------------
        encoded_past_mean_stats : dict
            'mean': np.ndarray (latent_dim,), 'variance': np.ndarray (latent_dim,).
        encoded_future_mean_stats : dict
            'mean': np.ndarray (latent_dim,), 'variance': np.ndarray (latent_dim,).
        """
        self.eval()
        # In observation space the future is used raw (never encoded), and it may
        # have a different feature dim than the input (MISO systems), so encoding it
        # with the input encoder is both meaningless and shape-incompatible. Only
        # compute future-mean stats when the future is actually encoded (latent space).
        encode_future = self.predictive_space == "latent"
        past_means, future_means = [], []
        loader = make_past_future_loader(X, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for X_past_batch, X_future_batch in loader:
                X_past_batch = X_past_batch.to(torch.float).to(self.device)
                enc_past_mean, _ = self.encoder(X_past_batch)
                # take the first timestamp of time series for the encoded past mean
                past_means.append(enc_past_mean[:, 0, :].cpu().numpy())
                if encode_future:
                    X_future_batch = X_future_batch.to(torch.float).to(self.device)
                    enc_future_mean, _ = self.encoder(X_future_batch)
                    # take the first timestamp of time series for the encoded future mean
                    future_means.append(enc_future_mean[:, 0, :].cpu().numpy())
        self.train()
        past_means = np.concatenate(past_means, axis=0)
        self.encoded_past_mean_stats = {
            "mean": np.mean(past_means, axis=0),
            "variance": np.var(past_means, axis=0),
        }
        if encode_future:
            future_means = np.concatenate(future_means, axis=0)
            self.encoded_future_mean_stats = {
                "mean": np.mean(future_means, axis=0),
                "variance": np.var(future_means, axis=0),
            }
        else:
            self.encoded_future_mean_stats = None
        if writer is not None:
            writer.add_histogram("encoded_mean_stats/encoded_past_mean/mean_in_latent_dimensions", self.encoded_past_mean_stats["mean"], step)
            writer.add_histogram("encoded_mean_stats/encoded_past_mean/variance_in_latent_dimensions", self.encoded_past_mean_stats["variance"], step)
            writer.add_scalar("encoded_mean_stats/encoded_past_mean/mean_over_dims", np.mean(self.encoded_past_mean_stats["mean"]), step)
            writer.add_scalar("encoded_mean_stats/encoded_past_mean/variance_over_dims", np.mean(self.encoded_past_mean_stats["variance"]), step)
            if encode_future:
                writer.add_histogram("encoded_mean_stats/encoded_future_mean/mean_in_latent_dimensions", self.encoded_future_mean_stats["mean"], step)
                writer.add_histogram("encoded_mean_stats/encoded_future_mean/variance_in_latent_dimensions", self.encoded_future_mean_stats["variance"], step)
                writer.add_scalar("encoded_mean_stats/encoded_future_mean/mean_over_dims", np.mean(self.encoded_future_mean_stats["mean"]), step)
                writer.add_scalar("encoded_mean_stats/encoded_future_mean/variance_over_dims", np.mean(self.encoded_future_mean_stats["variance"]), step)
        return self.encoded_past_mean_stats, self.encoded_future_mean_stats


    def fit(self, X, init_weights=None, epochs=100, batch_size=64, lr=1e-4, early_stop=10, writer=None, compute_encoded_mean_stats=True, verbose=True,
            epoch_callback=None, mask_logit_lr=None, check_grad_finite=False, neuron_dropout_p=0.0, neuron_dropout_seed=0, availability_mask=False,
            diagnose_mlp=False, availability_features="actual"):
        """
        Fit the CPIC model to the data X.

        Parameters
        ----------
        X : PastFutureDataset
            Input data as a PastFutureDataset object. Contains past and future time-series data.
        init_weights : np.ndarray, optional
            Initial weights for the encoder mean layer. The default is None.
        epochs : int, optional
            Number of training epochs. The default is 100.
        batch_size : int, optional
            Batch size for training. The default is 64.
        lr : float, optional
            Learning rate for the optimizer. The default is 1e-4.
        early_stop : int, optional
            Early stopping patience. The default is 10.
        writer : SummaryWriter, optional
            tensorBoardX SummaryWriter for logging. The default is None.
        compute_encoded_mean_stats : bool, optional
            If True, compute and store mean/variance of encoded past and future means after training,
            and log them to writer if provided. The default is True.
        epoch_callback : callable, optional
            If provided, called as ``epoch_callback(epoch, self)`` at the end of every
            epoch (after writer logging, before the early-stop check). Intended for
            experiment-side diagnostics that need per-epoch access to the model
            (e.g. probe R2 or per-feature gate curves) without coupling this generic
            trainer to experiment-specific labels. The default is None.
        mask_logit_lr : float, optional
            If provided, the FeatureMaskMLP gate logits (parameters whose name
            contains ``mask_logits``) are placed in their own optimizer param group
            with this learning rate, while all other parameters keep ``lr``. The
            gate logits receive a weak gradient and otherwise converge very slowly;
            a larger dedicated LR lets them reach their asymptote in far fewer
            epochs. No effect on encoders without gate logits. The default is None.
        """
        if not 0.0 <= neuron_dropout_p < 1.0:
            raise ValueError(
                f"neuron_dropout_p must satisfy 0 <= p < 1; got {neuron_dropout_p}"
            )
        if availability_features not in AVAILABILITY_FEATURES:
            raise ValueError(f"Unknown availability-features mode: {availability_features}")
        if not availability_mask and availability_features != "actual":
            raise ValueError("Non-actual availability features require availability_mask=True")
        if diagnose_mlp and (self.encoder_type != "mlp" or self.predictive_loss != "mi"
                             or self.predictive_space != "latent" or self.deterministic):
            raise ValueError("diagnose_mlp requires a stochastic MLP with latent-space MI prediction")
        self.mlp_diagnostics = []

        def grad_norm(grads):
            squares = [grad.detach().square().sum() for grad in grads if grad is not None]
            return float(torch.sqrt(torch.stack(squares).sum()).item()) if squares else 0.0

        def parameter_grad_norm(parameters):
            return grad_norm([param.grad for param in parameters])

        neuron_dropout_generator = None
        if neuron_dropout_p > 0.0:
            generator_device = "cuda" if str(self.device).startswith("cuda") else "cpu"
            neuron_dropout_generator = torch.Generator(device=generator_device)
            neuron_dropout_generator.manual_seed(int(neuron_dropout_seed))

        train_loader = make_past_future_loader(X, batch_size=batch_size, shuffle=True)
        infonce_upper_keys = [
            k for k in ("estimator_compress", "estimator_predictive")
            if self.mi_params.get(k) == "infonce_upper"
            and (k != "estimator_predictive" or self.predictive_loss == "mi")
        ]
        if infonce_upper_keys and batch_size < 2:
            raise ValueError(
                "batch_size must be >= 2 when using infonce_upper "
                f"({', '.join(infonce_upper_keys)}); got batch_size={batch_size}. "
                "InfoNCE upper bound needs at least one negative sample per batch."
            )
        # The loader keeps a final partial minibatch (drop_last=False). When the number of
        # windows is 1 modulo batch_size that minibatch holds ONE window, and the leave-one-out
        # infonce_upper bound is then 0/0 (log-mean-exp over zero negatives = NaN), which made
        # every epoch loss NaN and poisoned the weights. Such a minibatch is skipped; every
        # other minibatch, and every run without a size-1 remainder, is unchanged.
        self.n_skipped_single_window_batches = 0

        if self.xdim is None:
            self.xdim = X[0][0].shape[-1]
            self.encoder = StructuredEncoder(
                input_dim=self.xdim,
                output_dim=self.ydim,
                hidden_dim=self.hidden_dim,
                T=self.T,
                device=self.device,
                deterministic=self.deterministic,
                encoder_type=self.encoder_type,
                **self.encoder_kwargs,
            )
            self.encoder.to(self.device)

        if self.predictive_loss == "reconstruction":
            future_xdim = self.future_xdim
            if future_xdim is None:
                future_xdim = X[0][1].shape[-1]
            self._init_decoders(future_xdim)

        # initialize encoder weights
        if init_weights is not None:
            self.encoder._mean.weight = torch.nn.parameter.Parameter(
                torch.from_numpy(init_weights.T).to(self.encoder._mean.weight.dtype).to(self.device))
        self.init_weights = init_weights

        if mask_logit_lr is not None:
            mask_params, other_params = [], []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                (mask_params if "mask_logits" in name else other_params).append(p)
            if mask_params:
                optimizer = torch.optim.Adam(
                    [{"params": other_params, "lr": lr},
                     {"params": mask_params, "lr": mask_logit_lr}]
                )
            else:
                optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        else:
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        best_loss = np.inf
        best_I_compress = np.nan
        best_I_predictive = np.nan
        # Achieved rate at the final epoch (the honest converged I_compress), exposed
        # so callers can log it as a latent-quality metric without re-reading TB.
        self.final_mean_I_compress = float("nan")
        # Achieved predictive information at the final epoch. An estimator-native
        # latent-quality number (does not presuppose linear decodability, unlike the
        # position/velocity probe R2), logged by callers as a latent-quality metric.
        self.final_mean_I_predictive = float("nan")
        no_improve = 0 # counter for early stopping
        global_step = 0 # for tensorboard logging

        stats = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max} # for mutual information bounds

        if self.critic is not None and (
            self.init_weights is not None or self.encoder_type == "mlp"
        ):
            do_init = True
            optimizer_init = torch.optim.Adam(list(self.critic.parameters()), lr=lr)
        else:
            do_init = False

        use_reconstruction = self.predictive_loss == "reconstruction"
        predictive_label = "reconstruction_loss" if use_reconstruction else "I_predictive_bound"

        for epoch in tqdm.tqdm(range(epochs), disable=not verbose):
            # Rate warm-up: set the live beta for this epoch (no-op when warmup/ramp are 0).
            self.beta = self._beta_at_epoch(epoch)
            loss_by_epoch, I_compress_bound_by_epoch, I_predictive_bound_by_epoch = [], [], []
            for batch_idx, (X_past_batch, X_future_batch) in enumerate(train_loader):
                if infonce_upper_keys and X_past_batch.shape[0] < 2:
                    self.n_skipped_single_window_batches += 1
                    continue
                X_past_batch = X_past_batch.to(torch.float).to(self.device)
                X_future_batch = X_future_batch.to(torch.float).to(self.device)

                # Simulate a recording/session with missing neurons.
                #
                # One mask is shared by every window in this minibatch,
                # constant across time, and identical for past/future.
                #
                # When availability_mask=True, append the selected neuron
                # availability features:
                #
                #   [masked neural activity, availability mask]
                #
                # Thus N neural dimensions become 2N encoder inputs.
                if neuron_dropout_p > 0.0 or availability_mask:
                    n_neurons = X_past_batch.shape[-1]

                    if neuron_dropout_p > 0.0:
                        neuron_mask = (torch.rand(1, 1, n_neurons, device=self.device,
                                                  generator=neuron_dropout_generator,)
                                                  >= neuron_dropout_p).to(X_past_batch.dtype)
                    else:
                        neuron_mask = torch.ones(1, 1, n_neurons, device=self.device, dtype=X_past_batch.dtype,)

                    X_past_batch = X_past_batch * neuron_mask
                    X_future_batch = X_future_batch * neuron_mask

                    n_kept = int(neuron_mask.sum().item())

                    if availability_mask:
                        X_past_batch = append_features_torch(
                            X_past_batch, neuron_mask, availability_features)
                        X_future_batch = append_features_torch(
                            X_future_batch, neuron_mask, availability_features)

                    if epoch == 0 and len(loss_by_epoch) == 0:
                        print(
                            f"Neuron dropout p={neuron_dropout_p:.2f}: "
                            f"first batch keeps {n_kept}/{n_neurons} neurons | "
                            f"availability_mask={availability_mask} | "
                            f"availability_features={availability_features if availability_mask else 'none'} | "
                            f"encoder_input_dim={X_past_batch.shape[-1]}"
                        )

                diagnose_batch = diagnose_mlp and epoch in (0, 2, 3, 4, 8) and batch_idx == 0
                captured = {}
                if diagnose_batch:
                    captured["latents"] = []

                    def capture_encoder(_module, _inputs, output):
                        # The first two calls encode past and future; the third scores compression.
                        if len(captured["latents"]) < 2:
                            captured["latents"].append(tuple(t.detach() for t in output))

                    def capture_critic(_module, _inputs, output):
                        captured["scores"] = output.detach()

                    encoder_hook = self.encoder.register_forward_hook(capture_encoder)
                    critic_hook = self.critic.register_forward_hook(capture_critic)
                try:
                    loss, I_compress_bound, I_predictive_bound = self(X_past_batch, X_future_batch)
                finally:
                    if diagnose_batch:
                        encoder_hook.remove()
                        critic_hook.remove()

                if diagnose_batch:
                    mean_params = tuple(self.encoder._mean.parameters())
                    logvar_params = tuple(self.encoder._logvars.parameters())
                    encoder_params = mean_params + logvar_params
                    compress_grads = torch.autograd.grad(
                        self.beta * I_compress_bound, encoder_params,
                        retain_graph=True, allow_unused=True,
                    )
                    predictive_grads = torch.autograd.grad(
                        -self.beta1 * I_predictive_bound, encoder_params,
                        retain_graph=True, allow_unused=True,
                    )

                    (past_mean, past_vars), (future_mean, future_vars) = captured["latents"]
                    scores = captured["scores"]
                    diagonal = scores.diagonal()
                    off_diagonal_mean = (scores.sum() - diagonal.sum()) / (scores.numel() - diagonal.numel())
                    diagnostic = {
                        "epoch": epoch,
                        "batch_index": batch_idx,
                        "optimizer_phase": "critic_only" if do_init and epoch < epochs / 4 else "joint",
                        "beta": float(self.beta),
                        "availability_features": availability_features if availability_mask else None,
                        "n_kept_neurons": n_kept if (neuron_dropout_p > 0.0 or availability_mask) else X_past_batch.shape[-1],
                        "I_compress": float(I_compress_bound.detach().item()),
                        "I_predictive": float(I_predictive_bound.detach().item()),
                        "compress_mean_grad_norm": grad_norm(compress_grads[:len(mean_params)]),
                        "compress_logvar_grad_norm": grad_norm(compress_grads[len(mean_params):]),
                        "predictive_mean_grad_norm": grad_norm(predictive_grads[:len(mean_params)]),
                        "predictive_logvar_grad_norm": grad_norm(predictive_grads[len(mean_params):]),
                        "compress_mean_connected_params": sum(g is not None for g in compress_grads[:len(mean_params)]),
                        "compress_logvar_connected_params": sum(g is not None for g in compress_grads[len(mean_params):]),
                        "predictive_mean_connected_params": sum(g is not None for g in predictive_grads[:len(mean_params)]),
                        "predictive_logvar_connected_params": sum(g is not None for g in predictive_grads[len(mean_params):]),
                        "past_latent_mean_variance": float(past_mean.reshape(past_mean.shape[0], -1).var(dim=0, unbiased=False).mean().item()),
                        "future_latent_mean_variance": float(future_mean.reshape(future_mean.shape[0], -1).var(dim=0, unbiased=False).mean().item()),
                        "past_encoded_variance_median": float(past_vars.median().item()),
                        "future_encoded_variance_median": float(future_vars.median().item()),
                        "critic_score_margin": float((diagonal.mean() - off_diagonal_mean).item()),
                    }
                    if availability_mask:
                        diagnostic["first_layer"] = first_layer_stats(
                            X_past_batch, self.encoder._mean[0], n_neurons)
                        diagnostic["dropped_neurons"] = torch.where(
                            neuron_mask.reshape(-1) == 0)[0].cpu().tolist()
                        diagnostic["shared_neuron_mask_across_batch_and_time"] = bool(
                            torch.all(neuron_mask == neuron_mask[:, :1, :]))

                optimizer.zero_grad()
                if do_init:
                    optimizer_init.zero_grad()

                loss.backward()
                if diagnose_batch:
                    diagnostic["encoder_mean_grad_norm"] = parameter_grad_norm(mean_params)
                    diagnostic["encoder_logvar_grad_norm"] = parameter_grad_norm(logvar_params)
                    diagnostic["critic_grad_norm"] = parameter_grad_norm(self.critic.parameters())
                    diagnostic["encoder_mean_connected_params"] = sum(p.grad is not None for p in mean_params)
                    diagnostic["encoder_logvar_connected_params"] = sum(p.grad is not None for p in logvar_params)
                    diagnostic["critic_connected_params"] = sum(p.grad is not None for p in self.critic.parameters())
                    self.mlp_diagnostics.append(diagnostic)
                    print("MLP_DIAGNOSTIC " + json.dumps(diagnostic, sort_keys=True), flush=True)

                # Check if gradients are NaN
                grad_bool = True
                if check_grad_finite:
                    for name, param in ((n, p) for n, p in self.named_parameters()
                        if p.requires_grad and p.grad is not None):
                        if not torch.isfinite(param.grad).all():
                            print(f"Non-finite gradient at epoch {epoch}: {name}")
                            grad_bool = False
                            break

                if not grad_bool:
                    break
                if do_init and epoch < (epochs / 4):
                    optimizer_init.step()
                else:
                    optimizer.step()

                if writer:
                    writer.add_scalar("batch/loss", loss.item(), global_step)
                    writer.add_scalar("batch/I_compress", I_compress_bound.item(), global_step)
                    if use_reconstruction:
                        writer.add_scalar("batch/reconstruction_loss", I_predictive_bound.item(), global_step)
                    else:
                        writer.add_scalar("batch/I_predictive", I_predictive_bound.item(), global_step)
                    global_step += 1

                loss_by_epoch.append(loss.detach())
                I_compress_bound_by_epoch.append(I_compress_bound.detach())
                I_predictive_bound_by_epoch.append(I_predictive_bound.detach())
            
            mean_loss = torch.stack(loss_by_epoch).mean().item()
            mean_I_compress = torch.stack(I_compress_bound_by_epoch).mean().item()
            mean_I_predictive = torch.stack(I_predictive_bound_by_epoch).mean().item()
            self.final_mean_I_compress = float(mean_I_compress)
            self.final_mean_I_predictive = float(mean_I_predictive)
            print(
                f"Epoch {epoch}: loss={mean_loss:.4f}, I_compress_bound={mean_I_compress:.4f}, "
                f"{predictive_label}={mean_I_predictive:.4f}"
            )

            if writer:
                writer.add_scalar("epoch/loss/mean", mean_loss, global_step=epoch)
                
                if len(I_compress_bound_by_epoch) > 0:
                    for name, fn in stats.items():                    
                        writer.add_scalar(f"epoch/I_compress/{name}", fn(I_compress_bound_by_epoch), global_step=epoch) 
                    writer.add_histogram("epoch/I_compress_dist", np.array(I_compress_bound_by_epoch), epoch)

                if len(I_predictive_bound_by_epoch) > 0:
                    metric_prefix = "reconstruction_loss" if use_reconstruction else "I_predictive"
                    for name, fn in stats.items():
                        writer.add_scalar(f"epoch/{metric_prefix}/{name}", fn(I_predictive_bound_by_epoch), global_step=epoch)
                    writer.add_histogram(f"epoch/{metric_prefix}_dist", np.array(I_predictive_bound_by_epoch), epoch)

                if compute_encoded_mean_stats:
                    self.compute_encoded_mean_stats(X, batch_size=batch_size, writer=writer, step=epoch)

            if epoch_callback is not None:
                epoch_callback(epoch, self)

            if mean_loss < best_loss:
                best_loss = mean_loss
                best_I_compress = mean_I_compress
                best_I_predictive = mean_I_predictive
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= early_stop:
                    print("Early stopping...")
                    break

        if not np.isfinite(best_loss):
            raise RuntimeError(
                "Training did not produce a finite epoch loss. This usually indicates non-finite "
                "values in forward/backward (NaN/Inf), so no valid checkpoint could be selected."
            )
        return best_loss, best_I_compress, best_I_predictive


    def transform(self, X):
        """
        Encode the input data X into the latent space.
        
        Parameters
        ----------
        X : torch.Tensor
            Input data tensor.
            
        Returns
        -------
        encoded_X : torch.Tensor
            Encoded latent representations.
        """
        with torch.no_grad():
            encoded_X = self.encode(X.to(torch.float).to(self.device))
        return encoded_X
    

    def fit_transform(self, X, **kwargs):
        """
        Fit the CPIC model to the dataset and 
        encode the entire dataset into latent space.

        Parameters
        ----------
        X : PastFutureDataset
            Input data as a PastFutureDataset object. Contains past and future time-series data.
        **kwargs : dict
            Additional arguments for the fit method.
        
        Returns
        -------
        encoded_X : torch.Tensor
            Encoded latent representations.
        """
        self.fit(X, **kwargs)
        X_all = torch.cat([X[i][0].unsqueeze(0) for i in range(len(X))], dim=0)
        encoded_X = self.transform(X_all)
        return encoded_X


    def score(self, X_past, X_future):
        """
        Return the loss, I_compress_bound, and I_predictive_bound 
        estimates for given X_past and X_future.

        Parameters
        ----------
        X_past : torch.Tensor
            Past time-series data tensor.
        X_future : torch.Tensor
            Future time-series data tensor.

        Returns
        -------
        loss : float
            CPIC loss.
        I_compress_bound : float
            Estimated compression mutual information bound.
        I_predictive_bound : float
            Estimated predictive mutual information bound.
        """
        with torch.no_grad():
            loss, I_compress_bound, I_predictive_bound = self(X_past.float(), X_future.float())
        return loss.item(), I_compress_bound.item(), I_predictive_bound.item()


    def visualize_kernels(self, kernel_save_suffix=None, signature=None):
        """
        Visualize the convolutional kernels of ONLY an ConvSpatialEncoder, ConvSpatiotemporalEncoder, or ConvTemporalEncoder.

        Parameters
        ----------
        kernel_save_suffix : str, optional
            Optional suffix for kernel visualization directory. The default is None.
        signature : str or int, optional
            Signature/identifier for kernel visualization directory. The default is None.
        """
        if getattr(self.encoder, "encoder_type", None) in ('conv_spatial', 'conv_spatiotemporal', 'conv_temporal') and not self.encoder.linear_encoder:
            if signature is not None:
                if kernel_save_suffix is not None:
                    kernel_save_dir = f"kernel_visualizations/{signature}/{kernel_save_suffix}"
                else:
                    kernel_save_dir = f"kernel_visualizations/{signature}"
            else:
                if kernel_save_suffix is not None:
                    kernel_save_dir = f"kernel_visualizations/{kernel_save_suffix}"
                else:
                    kernel_save_dir = "kernel_visualizations"
            print(f'Visualizing kernels to {kernel_save_dir}...')
            visualize_conv_kernels(self, kernel_save_dir)
        else:
            raise ValueError("The encoder is not a ConvSpatialEncoder, ConvSpatiotemporalEncoder, or Conv1dTemporalEncoder.")
    

class SparseCPIC(CPIC):
    """
    Sparse CPIC model.
    """
    def __init__(self, gamma=0.1, **kwargs):
        super().__init__(**kwargs)
        # sparse regularization threshold
        self.gamma = gamma
        self.decoder_loss_lambda = 1.0
        
        # initialize decoder network for sparse regularization, use a linear decoder (no bias) for sparse regularization
        self.decoder = None
        if self.xdim is not None: # if xdim is not specified, initialize decoder network in fit method
            self.decoder = nn.Linear(self.ydim, self.xdim, bias=False)
            self.decoder.to(self.device)


    def forward(self, X_past, X_future, debug=False, decoder_loss_lambda=None):
        """
        Forward pass of the SparseCPIC model.

        Parameters
        ----------
        X_past : torch.Tensor
            Past time-series data tensor.
        X_future : torch.Tensor
            Future time-series data tensor.
        debug : bool, optional
            Whether to print debug information. The default is False.
        decoder_loss_lambda : float, optional
            Weight for decoder loss term. If None, uses self.decoder_loss_lambda.

        Returns
        -------
        L : torch.Tensor
            CPIC loss.
        I_compress_bound : torch.Tensor
            Estimated compression mutual information bound.
        I_predictive_bound : torch.Tensor
            Estimated predictive mutual information bound.
        decoder_loss : torch.Tensor
            Decoder loss.
        """    
        L, I_compress_bound, I_predictive_bound = super().forward(X_past, X_future, debug=debug)

        encoded_past_mean, encoded_past_vars = self.encoder(X_past)
        encoded_past = encoded_past_mean + torch.sqrt(encoded_past_vars) * \
                self._standard_normal_like(encoded_past_mean)
        # L1 proximal operator (soft-thresholding): sign(x) * max(|x| - gamma, 0)
        encoded_past_proximal = torch.sign(encoded_past) * torch.clamp(
            torch.abs(encoded_past) - self.gamma, min=0.0
        )
        # Straight-through: forward = proximal, backward = identity
        encoded_past_proximal = encoded_past_proximal.detach() + (encoded_past - encoded_past.detach())

        decoded_past = self.decoder(encoded_past_proximal)


        encoded_future_mean, encoded_future_vars = self.encoder(X_future)
        encoded_future = encoded_future_mean + torch.sqrt(encoded_future_vars) * \
            self._standard_normal_like(encoded_future_mean)
        # L1 proximal operator (soft-thresholding): sign(x) * max(|x| - gamma, 0)
        encoded_future_proximal = torch.sign(encoded_future) * torch.clamp(
            torch.abs(encoded_future) - self.gamma, min=0.0
        )
        # Straight-through: forward = proximal, backward = identity
        encoded_future_proximal = encoded_future_proximal.detach() + (encoded_future - encoded_future.detach())
        decoded_future = self.decoder(encoded_future_proximal) 

        decoder_loss = (torch.mean((decoded_past - X_past) ** 2) + torch.mean((decoded_future - X_future) ** 2)) / 2
        if decoder_loss_lambda is None:
            decoder_loss_lambda = self.decoder_loss_lambda
        L = L + decoder_loss_lambda * decoder_loss
            
        return L, I_compress_bound, I_predictive_bound, decoder_loss


    def fit(
        self,
        X,
        init_weights=None,
        epochs=100,
        batch_size=64,
        lr=1e-4,
        early_stop=10,
        writer=None,
        compute_encoded_mean_stats=True,
        decoder_loss_warmup=False,
        decoder_loss_warmup_epochs=None,
    ):
        """
        Fit the CPIC model to the data X.

        Parameters
        ----------
        X : PastFutureDataset
            Input data as a PastFutureDataset object. Contains past and future time-series data.
        init_weights : np.ndarray, optional
            Initial weights for the encoder mean layer. The default is None.
        epochs : int, optional
            Number of training epochs. The default is 100.
        batch_size : int, optional
            Batch size for training. The default is 64.
        lr : float, optional
            Learning rate for the optimizer. The default is 1e-4.
        early_stop : int, optional
            Early stopping patience. The default is 10.
        writer : SummaryWriter, optional
            tensorBoardX SummaryWriter for logging. The default is None.
        compute_encoded_mean_stats : bool, optional
            If True, compute and store mean/variance of encoded past and future means after training,
            and log them to writer if provided. The default is True.
        decoder_loss_warmup : bool, optional
            If True, linearly increase decoder loss weight from 0 to 1 across epochs.
            If False, use decoder loss weight of 1 for all epochs. The default is False.
        decoder_loss_warmup_epochs : int or None, optional
            Number of warmup epochs before decoder loss weight reaches 1.0.
            If None, defaults to ``epochs`` (full-run warmup).
        """
        train_loader = make_past_future_loader(X, batch_size=batch_size, shuffle=True)
        infonce_upper_keys = [
            k for k in ("estimator_compress", "estimator_predictive")
            if self.mi_params.get(k) == "infonce_upper"
        ]
        if infonce_upper_keys and batch_size < 2:
            raise ValueError(
                "batch_size must be >= 2 when using infonce_upper "
                f"({', '.join(infonce_upper_keys)}); got batch_size={batch_size}. "
                "InfoNCE upper bound needs at least one negative sample per batch."
            )
        # The loader keeps a final partial minibatch (drop_last=False). When the number of
        # windows is 1 modulo batch_size that minibatch holds ONE window, and the leave-one-out
        # infonce_upper bound is then 0/0 (log-mean-exp over zero negatives = NaN), which made
        # every epoch loss NaN and poisoned the weights. Such a minibatch is skipped; every
        # other minibatch, and every run without a size-1 remainder, is unchanged.
        self.n_skipped_single_window_batches = 0

        if self.xdim is None:
            self.xdim = X[0][0].shape[-1]
            self.encoder = StructuredEncoder(
                input_dim=self.xdim,
                output_dim=self.ydim,
                hidden_dim=self.hidden_dim,
                T=self.T,
                device=self.device,
                deterministic=self.deterministic,
                encoder_type=self.encoder_type,
                **self.encoder_kwargs,
            )
            self.encoder.to(self.device)

            self.decoder = nn.Linear(self.ydim, self.xdim, bias=False)
            self.decoder.to(self.device)

        # initialize encoder weights
        if init_weights is not None:
            self.encoder._mean.weight = torch.nn.parameter.Parameter(
                torch.from_numpy(init_weights.T).to(self.encoder._mean.weight.dtype).to(self.device))
        self.init_weights = init_weights
                
        # initialize decoder weights using random normal distribution (weight shape is (out_features, in_features) = (xdim, ydim))
        self.decoder.weight = torch.nn.parameter.Parameter(
            torch.randn(self.xdim, self.ydim).to(self.device))

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        best_loss = np.inf
        best_I_compress = np.nan
        best_I_predictive = np.nan
        best_decoder_loss = np.nan
        no_improve = 0 # counter for early stopping
        global_step = 0 # for tensorboard logging

        stats = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max} # for mutual information bounds

        if self.init_weights is not None:
            do_init = True
            optimizer_init = torch.optim.Adam(list(self.critic.parameters()), lr=lr)
        else:
            do_init = False

        for epoch in tqdm.tqdm(range(epochs)):
            if decoder_loss_warmup:
                if decoder_loss_warmup_epochs is None:
                    warmup_epochs = max(epochs, 1)
                else:
                    warmup_epochs = int(decoder_loss_warmup_epochs)
                    if warmup_epochs < 0:
                        raise ValueError(
                            f"decoder_loss_warmup_epochs must be >= 0, got {decoder_loss_warmup_epochs}."
                        )
                warmup_epochs_minus_one = max(warmup_epochs - 1, 0)
                if warmup_epochs_minus_one == 0:
                    self.decoder_loss_lambda = 1.0
                else:
                    self.decoder_loss_lambda = min(epoch / warmup_epochs_minus_one, 1.0)
            else:
                self.decoder_loss_lambda = 1.0
            loss_by_epoch, I_compress_bound_by_epoch, I_predictive_bound_by_epoch, decoder_loss_by_epoch = [], [], [], []
            for X_past_batch, X_future_batch in train_loader:
                if infonce_upper_keys and X_past_batch.shape[0] < 2:
                    self.n_skipped_single_window_batches += 1
                    continue
                X_past_batch = X_past_batch.to(torch.float).to(self.device)
                X_future_batch = X_future_batch.to(torch.float).to(self.device)

                loss, I_compress_bound, I_predictive_bound, decoder_loss = self(
                    X_past_batch,
                    X_future_batch,
                    decoder_loss_lambda=self.decoder_loss_lambda,
                )

                optimizer.zero_grad()
                if do_init:
                    optimizer_init.zero_grad()

                loss.backward()

                # Check if gradients are NaN
                grad_bool = True
                for name, param in ((n, p) for n, p in self.named_parameters() if p.requires_grad):
                    if not torch.isfinite(param.grad).all():
                        print(epoch, name, torch.isfinite(param.grad).all())
                        grad_bool = False
                        break
                if not grad_bool:
                    break
                if do_init and epoch < (epochs / 4):
                    optimizer_init.step()
                else:
                    optimizer.step()

                if writer:
                    writer.add_scalar("batch/loss", loss.item(), global_step)
                    writer.add_scalar("batch/I_compress", I_compress_bound.item(), global_step)
                    writer.add_scalar("batch/I_predictive", I_predictive_bound.item(), global_step)
                    writer.add_scalar("batch/decoder_loss", decoder_loss.item(), global_step)
                    writer.add_scalar("batch/decoder_loss_lambda", self.decoder_loss_lambda, global_step)
                    global_step += 1

                loss_by_epoch.append(loss.item())
                I_compress_bound_by_epoch.append(I_compress_bound.item())
                I_predictive_bound_by_epoch.append(I_predictive_bound.item())
                decoder_loss_by_epoch.append(decoder_loss.item())
            
            mean_loss = np.mean(loss_by_epoch)
            mean_I_compress = np.mean(I_compress_bound_by_epoch)
            mean_I_predictive = np.mean(I_predictive_bound_by_epoch)
            mean_decoder_loss = np.mean(decoder_loss_by_epoch)
            print(f"Epoch {epoch}: loss={mean_loss:.4f}, I_compress_bound={mean_I_compress:.4f}, I_predictive_bound={mean_I_predictive:.4f}, decoder_loss={mean_decoder_loss:.4f}")
            if writer:
                writer.add_scalar("epoch/loss/mean", mean_loss, global_step=epoch)
                writer.add_scalar("epoch/decoder_loss_lambda", self.decoder_loss_lambda, global_step=epoch)
                
                if len(I_compress_bound_by_epoch) > 0:
                    for name, fn in stats.items():                    
                        writer.add_scalar(f"epoch/I_compress/{name}", fn(I_compress_bound_by_epoch), global_step=epoch) 
                    writer.add_histogram("epoch/I_compress_dist", np.array(I_compress_bound_by_epoch), epoch)

                if len(I_predictive_bound_by_epoch) > 0:
                    for name, fn in stats.items():                    
                        writer.add_scalar(f"epoch/I_predictive/{name}", fn(I_predictive_bound_by_epoch), global_step=epoch)
                    writer.add_histogram("epoch/I_predictive_dist", np.array(I_predictive_bound_by_epoch), epoch)

                if len(decoder_loss_by_epoch) > 0:
                    for name, fn in stats.items():                    
                        writer.add_scalar(f"epoch/decoder_loss/{name}", fn(decoder_loss_by_epoch), global_step=epoch)
                    writer.add_histogram("epoch/decoder_loss_dist", np.array(decoder_loss_by_epoch), epoch)

                if compute_encoded_mean_stats:
                    self.compute_encoded_mean_stats(X, batch_size=batch_size, writer=writer, step=epoch)

            if mean_loss < best_loss:
                best_loss = mean_loss
                best_I_compress = mean_I_compress
                best_I_predictive = mean_I_predictive
                best_decoder_loss = mean_decoder_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= early_stop:
                    print("Early stopping...")
                    break

        if not np.isfinite(best_loss):
            raise RuntimeError(
                "Training did not produce a finite epoch loss. This usually indicates non-finite "
                "values in forward/backward (NaN/Inf), so no valid checkpoint could be selected."
            )
        return best_loss, best_I_compress, best_I_predictive, best_decoder_loss
